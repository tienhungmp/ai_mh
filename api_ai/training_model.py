import os
import re
import json
import pickle
from datetime import datetime
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------
# Helper utilities
# -----------------------
def normalize_text_simple(text):
    """Basic preprocessing: lowercase, remove extra spaces, remove punctuation (keep diacritics)."""
    if pd.isna(text):
        return ""
    text = str(text).lower().strip()
    # remove punctuation (basic ASCII punctuation). Keep unicode letters (Vietnamese).
    text = re.sub(r"[!\"#\$%&'\(\)\*\+,\-./:;<=>\?@\[\\\]\^_`{\|}~]", " ", text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def fuzzy_ratio(a, b):
    """Return a fuzzy similarity ratio between 0 and 1 using SequenceMatcher."""
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()

def safe_get(d, key, default=""):
    v = d.get(key, default)
    return v if v is not None else default

# -----------------------
# Main class
# -----------------------
class StudyRecommenderV2:
    def __init__(self,
                 tfidf_max_features=5000,
                 tfidf_ngram_range=(1,2),
                 min_df=2,
                 use_svd=True,
                 svd_components=200,
                 random_state=42):
        # Vectorizer for text (title + author + field + subject + description)
        self.vectorizer = TfidfVectorizer(
            max_features=tfidf_max_features,
            ngram_range=tfidf_ngram_range,
            min_df=min_df,
            token_pattern=r'(?u)\b\w+\b'
        )
        self.use_svd = use_svd
        self.svd_components = svd_components if use_svd else None
        self.svd = TruncatedSVD(n_components=svd_components, random_state=random_state) if use_svd else None

        # Data placeholders
        self.books_df = None
        self.text_matrix = None    # TF-IDF or SVD-transformed matrix
        self.raw_tfidf = None      # raw TF-IDF sparse matrix (optional)
        self.is_trained = False

        # mapping normalizations (level/field small canonicalization)
        self.level_map = {
            # common variants -> canonical
            'beginner': 'Beginner',
            'basic': 'Beginner',
            'novice': 'Beginner',
            'intermediate': 'Intermediate',
            'mid': 'Intermediate',
            'advanced': 'Advanced',
            'expert': 'Advanced'
        }
        # field map can be extended by user
        self.field_aliases = {
            'thiết kế': 'Design',
            'design': 'Design',
            'khoa học': 'Science',
            'science': 'Science',
            'technology': 'Technology',
            'công nghệ': 'Technology',
            'lập trình': 'Programming',
            'programming': 'Programming',
            'embedded': 'Embedded',
            'nhúng': 'Embedded'
        }

    # -------------------
    # Data loading
    # -------------------
    def load_data_from_csv(self, books_csv_path, encoding='utf-8'):
        try:
            print(f"📂 Loading books CSV from: {books_csv_path}")
            df = pd.read_csv(books_csv_path, encoding=encoding)
            expected = ['title', 'author', 'description', 'level', 'field', 'subject']
            missing = [c for c in expected if c not in df.columns]
            if missing:
                raise ValueError(f"CSV missing required columns: {missing}")

            # Fill NAs
            for c in expected:
                df[c] = df[c].fillna('')

            # Preprocess columns
            df['title_proc'] = df['title'].apply(normalize_text_simple)
            df['author_proc'] = df['author'].apply(normalize_text_simple)
            df['description_proc'] = df['description'].apply(normalize_text_simple)
            df['subject_proc'] = df['subject'].apply(normalize_text_simple)
            df['field_proc'] = df['field'].apply(normalize_text_simple)
            df['level_proc'] = df['level'].apply(normalize_text_simple)

            self.books_df = df.reset_index(drop=True)
            print(f"✓ Loaded {len(self.books_df)} books")
            return True
        except Exception as e:
            print(f"❌ Error loading CSV: {e}")
            return False

    # -------------------
    # Training
    # -------------------
    def train(self, min_description_len=30, verbose=True):
        if self.books_df is None:
            raise ValueError("No books loaded. Call load_data_from_csv() first.")

        # Basic dataset health check
        if verbose:
            self.evaluate_dataset_insights(min_description_len=min_description_len)

        # Build combined text feature
        combined_text = (
            self.books_df['title_proc'].fillna('') + ' ' +
            self.books_df['author_proc'].fillna('') + ' ' +
            self.books_df['field_proc'].fillna('') + ' ' +
            self.books_df['subject_proc'].fillna('') + ' ' +
            self.books_df['description_proc'].fillna('')
        ).astype(str)

        # Fit TF-IDF
        if verbose: print("🔧 Fitting TF-IDF vectorizer...")
        tfidf = self.vectorizer.fit_transform(combined_text)
        self.raw_tfidf = tfidf

        # Optionally reduce dims with SVD for better cosine behavior
        if self.use_svd:
            if verbose: print(f"🔧 Applying TruncatedSVD (n_components={self.svd_components})...")
            # Fit SVD on TF-IDF
            reduced = self.svd.fit_transform(tfidf)
            self.text_matrix = reduced
        else:
            # use dense TF-IDF (may be large); convert to dense for cosine computations
            if verbose: print("⚠ Using dense TF-IDF matrix (may be memory heavy).")
            self.text_matrix = tfidf.toarray()

        self.is_trained = True
        if verbose:
            print("✓ Training completed.")
            print(f"  - Books: {len(self.books_df)}")
            print(f"  - TF-IDF vocab size: {len(self.vectorizer.vocabulary_)}")
            if self.use_svd:
                print(f"  - SVD components: {self.svd_components}")

    def evaluate_dataset_insights(self, min_description_len=30):
        n = len(self.books_df)
        short_desc = (self.books_df['description_proc'].str.len() < min_description_len).sum()
        empty_desc = (self.books_df['description_proc'].str.strip() == '').sum()
        unique_fields = self.books_df['field_proc'].nunique()
        unique_levels = self.books_df['level_proc'].nunique()
        print("📊 Dataset insights:")
        print(f"  - total books: {n}")
        print(f"  - empty descriptions: {empty_desc}")
        print(f"  - descriptions shorter than {min_description_len} chars: {short_desc}")
        print(f"  - unique fields: {unique_fields}")
        print(f"  - unique levels: {unique_levels}")

    # -------------------
    # Scoring & Recommend
    # -------------------
    def _normalize_level(self, s):
        s2 = normalize_text_simple(s)
        if not s2:
            return ""
        # direct exact canonical map
        for k,v in self.level_map.items():
            if k in s2:
                return v
        # fuzzy attempt
        best = None; best_score = 0.0
        for k,v in self.level_map.items():
            r = fuzzy_ratio(s2, k)
            if r > best_score:
                best_score = r; best = v
        if best_score > 0.6:
            return best
        # fallback title-case
        return s.strip().title()

    def _normalize_field(self, s):
        s2 = normalize_text_simple(s)
        if not s2:
            return ""
        for k,v in self.field_aliases.items():
            if k in s2:
                return v
        # fuzzy compare top aliases
        best = None; best_score = 0.0
        for k,v in self.field_aliases.items():
            r = fuzzy_ratio(s2, k)
            if r > best_score:
                best_score = r; best = v
        if best_score > 0.6:
            return best
        return s.strip().title()

    def _compute_content_similarity(self, user_text):
        """Return cosine similarity array between user_text and all books (0..1)."""
        user_proc = normalize_text_simple(user_text)
        if not user_proc:
            return np.zeros(len(self.books_df))
        user_vec = self.vectorizer.transform([user_proc])
        if self.use_svd:
            user_vec_reduced = self.svd.transform(user_vec)
            sims = cosine_similarity(user_vec_reduced, self.text_matrix)[0]
        else:
            sims = cosine_similarity(user_vec, self.text_matrix)[0]
        # ensure non-negative, scale to 0..1
        sims = np.clip(sims, 0.0, None)
        # normalize by max if max>0 to keep between 0..1
        maxv = sims.max()
        if maxv > 0:
            sims = sims / maxv
        return sims

    def _goal_alignment_score(self, book_row, user_goal):
        """Simple goal keyword matching (returns 0..1)."""
        user_goal_l = normalize_text_simple(user_goal)
        if not user_goal_l:
            return 0.0
        desc = normalize_text_simple(book_row.get('description', '') + ' ' + book_row.get('title', ''))
        # keywords map - can extend
        goal_keywords = {
            'tìm việc': ['thực tế', 'dự án', 'portfolio', 'career', 'job', 'interview', 'practical'],
            'job hunting': ['practical', 'project', 'portfolio', 'career', 'interview'],
            'học thuật': ['research', 'theory', 'academic', 'scientific'],
            'academic': ['research', 'theory', 'academic', 'scientific']
        }
        score = 0.0
        for key, kws in goal_keywords.items():
            if key in user_goal_l:
                for kw in kws:
                    if kw in desc:
                        score = 1.0
                        break
                break
        # fallback fuzzy on goal vs title/desc
        if score == 0.0:
            score = fuzzy_ratio(user_goal_l, desc)
            # cap small values
            score = min(score, 1.0)
        return float(score)

    def calculate_relevance_scores(self, user_input, weights=None):
        """
        Returns array of scores for all books.
        weights = dict with keys content, level, field, goal, sum doesn't have to be 1.
        final score normalized to 0..100
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        # default weights
        if weights is None:
            weights = {'content': 50.0, 'level': 20.0, 'field': 20.0, 'goal': 10.0}

        # compute content similarity
        user_text = f"{safe_get(user_input,'subject','')} {safe_get(user_input,'goal','')} {safe_get(user_input,'level','')}"
        content_sims = self._compute_content_similarity(user_text)  # normalized 0..1

        # compute level match (soft)
        user_level_norm = self._normalize_level(safe_get(user_input,'level',''))
        level_scores = []
        for _, row in self.books_df.iterrows():
            book_level_norm = self._normalize_level(row.get('level',''))
            # fuzzy ratio between the normalized labels (e.g., 'Intermediate' vs 'Advanced')
            r = fuzzy_ratio(user_level_norm.lower(), book_level_norm.lower()) if user_level_norm and book_level_norm else 0.0
            # small boost if exact
            if user_level_norm and book_level_norm and user_level_norm == book_level_norm:
                r = max(r, 1.0)
            level_scores.append(r)
        level_scores = np.array(level_scores)

        # compute field match (soft)
        user_field_norm = self._normalize_field(safe_get(user_input,'field',''))
        field_scores = []
        for _, row in self.books_df.iterrows():
            book_field_norm = self._normalize_field(row.get('field',''))
            r = fuzzy_ratio(user_field_norm.lower(), book_field_norm.lower()) if user_field_norm and book_field_norm else 0.0
            if user_field_norm and book_field_norm and user_field_norm == book_field_norm:
                r = max(r, 1.0)
            field_scores.append(r)
        field_scores = np.array(field_scores)

        # goal alignment
        goal_scores = np.array([self._goal_alignment_score(row, safe_get(user_input,'goal','')) for _, row in self.books_df.iterrows()])

        # combine with weights
        w_content = weights.get('content', 50.0)
        w_level = weights.get('level', 20.0)
        w_field = weights.get('field', 20.0)
        w_goal = weights.get('goal', 10.0)

        combined = (content_sims * w_content) + (level_scores * w_level) + (field_scores * w_field) + (goal_scores * w_goal)

        # normalize combined to 0..100
        minv, maxv = combined.min(), combined.max()
        if maxv > minv:
            combined_norm = (combined - minv) / (maxv - minv) * 100.0
        else:
            combined_norm = np.zeros_like(combined)

        return combined_norm

    def recommend(self, user_input, top_n=5, weights=None):
        """
        user_input: dict with keys subject, level, goal, field, userId, userName
        returns JSON-like dict with recommended books + timeline
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        scores = self.calculate_relevance_scores(user_input, weights=weights)
        idx_sorted = np.argsort(-scores)
        top_idx = idx_sorted[:top_n]

        recommended = []
        for rank, idx in enumerate(top_idx):
            row = self.books_df.iloc[idx]
            recommended.append({
                "_id": f"book_{idx}",
                "title": row['title'],
                "author": row['author'],
                "description": row['description'],
                "image": f"https://images.unsplash.com/photo-{1543002588000 + (idx % 1000)}?w=300&h=400&fit=crop",
                "level": row['level'],
                "field": row['field'],
                "subject": row['subject'],
                "relevance_score": float(round(float(scores[idx]), 2)),
                "rank": rank + 1,
                "index": int(idx)
            })

        timeline = self._generate_smart_timeline(user_input, recommended)

        return {
            "books": recommended,
            "timeline": timeline,
            "userId": safe_get(user_input, 'userId', 'anonymous'),
            "userName": safe_get(user_input, 'userName', 'Anonymous User'),
            "_id": f"rec_{int(datetime.now().timestamp())}",
            "createdAt": datetime.now().isoformat(),
            "query": {
                "subject": safe_get(user_input, 'subject', ''),
                "level": safe_get(user_input, 'level', ''),
                "goal": safe_get(user_input, 'goal', ''),
                "field": safe_get(user_input, 'field', '')
            }
        }

    def _generate_smart_timeline(self, user_input, recommended_books):
        """
        Generate a smart, non-overlapping learning timeline based on user input and recommended books.
        Uses intelligent book distribution and context-aware phase generation.
        """
        subject = safe_get(user_input, 'subject', '').strip()
        level = safe_get(user_input, 'level', 'Intermediate').strip()
        goal = safe_get(user_input, 'goal', '').strip()
        field = safe_get(user_input, 'field', '').strip()
        
        level_norm = self._normalize_level(level).lower()
        goal_lower = goal.lower()
        is_vietnamese = any(ord(c) > 127 for c in subject) or 'việt' in subject.lower()
        
        # Determine learning path based on user level
        if 'beginner' in level_norm:
            num_phases = 4
            base_weeks = 16
            phase_distribution = [0.30, 0.35, 0.25, 0.10]  # % of total time
        elif 'advanced' in level_norm:
            num_phases = 3
            base_weeks = 10
            phase_distribution = [0.25, 0.40, 0.35]
        else:  # intermediate
            num_phases = 4
            base_weeks = 12
            phase_distribution = [0.25, 0.30, 0.30, 0.15]
        
        # Adjust for job hunting goal
        if 'tìm việc' in goal_lower or 'job' in goal_lower or 'career' in goal_lower:
            base_weeks += 4
            num_phases = 4
        
        # Sort books by relevance and level for smart distribution
        sorted_books = sorted(recommended_books, key=lambda x: (
            self._get_level_priority(x.get('level', 'Intermediate')),
            -x.get('relevance_score', 0)
        ))
        
        # Distribute books across phases (NO OVERLAP)
        books_per_phase = max(1, len(sorted_books) // num_phases)
        phase_books = []
        used_book_ids = set()
        
        for i in range(num_phases):
            start_idx = i * books_per_phase
            end_idx = start_idx + books_per_phase if i < num_phases - 1 else len(sorted_books)
            
            phase_book_list = []
            for book in sorted_books[start_idx:end_idx]:
                book_id = book.get('_id', book.get('title'))
                if book_id not in used_book_ids:
                    phase_book_list.append(book)
                    used_book_ids.add(book_id)
            
            phase_books.append(phase_book_list)
        
        # Build timeline
        timeline = []
        week_counter = 1
        
        # Generate phases based on user level
        if 'beginner' in level_norm:
            timeline = self._create_beginner_timeline(
                subject, goal, field, phase_books, phase_distribution, 
                base_weeks, week_counter, is_vietnamese
            )
        elif 'advanced' in level_norm:
            timeline = self._create_advanced_timeline(
                subject, goal, field, phase_books, phase_distribution,
                base_weeks, week_counter, is_vietnamese
            )
        else:  # intermediate
            timeline = self._create_intermediate_timeline(
                subject, goal, field, phase_books, phase_distribution,
                base_weeks, week_counter, is_vietnamese
            )
        
        return timeline
    
    def _get_level_priority(self, level_str):
        """Return priority number for level (lower = earlier in timeline)"""
        level_norm = self._normalize_level(level_str).lower()
        if 'beginner' in level_norm or 'basic' in level_norm:
            return 1
        elif 'intermediate' in level_norm:
            return 2
        elif 'advanced' in level_norm:
            return 3
        return 2
    
    def _create_beginner_timeline(self, subject, goal, field, phase_books, 
                                   distribution, total_weeks, start_week, is_vn):
        """Create timeline optimized for beginners"""
        timeline = []
        week = start_week
        
        # Phase 1: Getting Started & Fundamentals
        duration = max(4, int(total_weeks * distribution[0]))
        timeline.append({
            "_id": "phase_0",
            "phase": "Giai đoạn 1: Làm quen & Nền tảng" if is_vn else "Phase 1: Getting Started",
            "duration": f"Tuần {week}-{week + duration - 1}" if is_vn else f"Week {week}-{week + duration - 1}",
            "title": f"Làm quen với {subject}" if is_vn else f"Introduction to {subject}",
            "description": self._create_smart_description(phase_books[0], "beginner_intro", subject, goal, is_vn),
            "books": [{"title": b['title'], "author": b['author'], "_id": b['_id']} for b in phase_books[0]],
            "milestones": self._create_milestones("beginner_intro", subject, is_vn)
        })
        week += duration
        
        # Phase 2: Core Concepts
        duration = max(5, int(total_weeks * distribution[1]))
        timeline.append({
            "_id": "phase_1",
            "phase": "Giai đoạn 2: Kiến thức cốt lõi" if is_vn else "Phase 2: Core Concepts",
            "duration": f"Tuần {week}-{week + duration - 1}" if is_vn else f"Week {week}-{week + duration - 1}",
            "title": f"Kiến thức cơ bản {subject}" if is_vn else f"Core {subject} Skills",
            "description": self._create_smart_description(phase_books[1], "core_learning", subject, goal, is_vn),
            "books": [{"title": b['title'], "author": b['author'], "_id": b['_id']} for b in phase_books[1]],
            "milestones": self._create_milestones("core_learning", subject, is_vn)
        })
        week += duration
        
        # Phase 3: Practice & Application
        duration = max(4, int(total_weeks * distribution[2]))
        timeline.append({
            "_id": "phase_2",
            "phase": "Giai đoạn 3: Thực hành" if is_vn else "Phase 3: Practice & Application",
            "duration": f"Tuần {week}-{week + duration - 1}" if is_vn else f"Week {week}-{week + duration - 1}",
            "title": f"Thực hành {subject}" if is_vn else f"Hands-on {subject}",
            "description": self._create_smart_description(phase_books[2], "practice", subject, goal, is_vn),
            "books": [{"title": b['title'], "author": b['author'], "_id": b['_id']} for b in phase_books[2]],
            "milestones": self._create_milestones("practice", subject, is_vn)
        })
        week += duration
        
        # Phase 4: Portfolio/Project (especially for job hunting)
        duration = max(2, int(total_weeks * distribution[3]))
        goal_lower = goal.lower()
        if 'tìm việc' in goal_lower or 'job' in goal_lower:
            title = f"Xây dựng Portfolio & Chuẩn bị phỏng vấn" if is_vn else "Portfolio & Interview Prep"
            desc = self._create_smart_description(phase_books[3], "portfolio_job", subject, goal, is_vn)
        else:
            title = f"Dự án tổng hợp" if is_vn else "Capstone Project"
            desc = self._create_smart_description(phase_books[3], "capstone", subject, goal, is_vn)
        
        timeline.append({
            "_id": "phase_3",
            "phase": "Giai đoạn 4: Tổng hợp" if is_vn else "Phase 4: Integration",
            "duration": f"Tuần {week}-{week + duration - 1}" if is_vn else f"Week {week}-{week + duration - 1}",
            "title": title,
            "description": desc,
            "books": [{"title": b['title'], "author": b['author'], "_id": b['_id']} for b in phase_books[3]],
            "milestones": self._create_milestones("portfolio_job" if 'job' in goal_lower else "capstone", subject, is_vn)
        })
        
        return timeline
    
    def _create_intermediate_timeline(self, subject, goal, field, phase_books,
                                      distribution, total_weeks, start_week, is_vn):
        """Create timeline optimized for intermediate learners"""
        timeline = []
        week = start_week
        
        # Phase 1: Review & Strengthen
        duration = max(3, int(total_weeks * distribution[0]))
        timeline.append({
            "_id": "phase_0",
            "phase": "Giai đoạn 1: Ôn tập & Củng cố" if is_vn else "Phase 1: Review & Strengthen",
            "duration": f"Tuần {week}-{week + duration - 1}" if is_vn else f"Week {week}-{week + duration - 1}",
            "title": f"Củng cố nền tảng {subject}" if is_vn else f"Strengthen {subject} Foundation",
            "description": self._create_smart_description(phase_books[0], "intermediate_review", subject, goal, is_vn),
            "books": [{"title": b['title'], "author": b['author'], "_id": b['_id']} for b in phase_books[0]],
            "milestones": self._create_milestones("intermediate_review", subject, is_vn)
        })
        week += duration
        
        # Phase 2: Advanced Concepts
        duration = max(4, int(total_weeks * distribution[1]))
        timeline.append({
            "_id": "phase_1",
            "phase": "Giai đoạn 2: Kiến thức nâng cao" if is_vn else "Phase 2: Advanced Concepts",
            "duration": f"Tuần {week}-{week + duration - 1}" if is_vn else f"Week {week}-{week + duration - 1}",
            "title": f"Kỹ thuật nâng cao {subject}" if is_vn else f"Advanced {subject} Techniques",
            "description": self._create_smart_description(phase_books[1], "advanced_concepts", subject, goal, is_vn),
            "books": [{"title": b['title'], "author": b['author'], "_id": b['_id']} for b in phase_books[1]],
            "milestones": self._create_milestones("advanced_concepts", subject, is_vn)
        })
        week += duration
        
        # Phase 3: Specialization
        duration = max(3, int(total_weeks * distribution[2]))
        timeline.append({
            "_id": "phase_2",
            "phase": "Giai đoạn 3: Chuyên môn hóa" if is_vn else "Phase 3: Specialization",
            "duration": f"Tuần {week}-{week + duration - 1}" if is_vn else f"Week {week}-{week + duration - 1}",
            "title": f"Chuyên sâu {field or subject}" if is_vn else f"Specialize in {field or subject}",
            "description": self._create_smart_description(phase_books[2], "specialization", subject, goal, is_vn),
            "books": [{"title": b['title'], "author": b['author'], "_id": b['_id']} for b in phase_books[2]],
            "milestones": self._create_milestones("specialization", subject, is_vn)
        })
        week += duration
        
        # Phase 4: Professional Application
        duration = max(2, int(total_weeks * distribution[3]))
        timeline.append({
            "_id": "phase_3",
            "phase": "Giai đoạn 4: Ứng dụng chuyên nghiệp" if is_vn else "Phase 4: Professional Application",
            "duration": f"Tuần {week}-{week + duration - 1}" if is_vn else f"Week {week}-{week + duration - 1}",
            "title": f"Dự án thực tế & Portfolio" if is_vn else "Real-world Projects & Portfolio",
            "description": self._create_smart_description(phase_books[3], "professional", subject, goal, is_vn),
            "books": [{"title": b['title'], "author": b['author'], "_id": b['_id']} for b in phase_books[3]],
            "milestones": self._create_milestones("professional", subject, is_vn)
        })
        
        return timeline
    
    def _create_advanced_timeline(self, subject, goal, field, phase_books,
                                   distribution, total_weeks, start_week, is_vn):
        """Create timeline optimized for advanced learners"""
        timeline = []
        week = start_week
        
        # Phase 1: Mastery & Edge Cases
        duration = max(3, int(total_weeks * distribution[0]))
        timeline.append({
            "_id": "phase_0",
            "phase": "Giai đoạn 1: Tinh thông" if is_vn else "Phase 1: Mastery",
            "duration": f"Tuần {week}-{week + duration - 1}" if is_vn else f"Week {week}-{week + duration - 1}",
            "title": f"Thành thạo {subject}" if is_vn else f"Master {subject}",
            "description": self._create_smart_description(phase_books[0], "mastery", subject, goal, is_vn),
            "books": [{"title": b['title'], "author": b['author'], "_id": b['_id']} for b in phase_books[0]],
            "milestones": self._create_milestones("mastery", subject, is_vn)
        })
        week += duration
        
        # Phase 2: Expert Techniques & Research
        duration = max(4, int(total_weeks * distribution[1]))
        timeline.append({
            "_id": "phase_1",
            "phase": "Giai đoạn 2: Kỹ thuật chuyên gia" if is_vn else "Phase 2: Expert Techniques",
            "duration": f"Tuần {week}-{week + duration - 1}" if is_vn else f"Week {week}-{week + duration - 1}",
            "title": f"Kỹ thuật chuyên gia {subject}" if is_vn else f"Expert-level {subject}",
            "description": self._create_smart_description(phase_books[1], "expert", subject, goal, is_vn),
            "books": [{"title": b['title'], "author": b['author'], "_id": b['_id']} for b in phase_books[1]],
            "milestones": self._create_milestones("expert", subject, is_vn)
        })
        week += duration
        
        # Phase 3: Industry Application / Thought Leadership
        duration = max(3, int(total_weeks * distribution[2]))
        timeline.append({
            "_id": "phase_2",
            "phase": "Giai đoạn 3: Ứng dụng thực chiến" if is_vn else "Phase 3: Industry Application",
            "duration": f"Tuần {week}-{week + duration - 1}" if is_vn else f"Week {week}-{week + duration - 1}",
            "title": f"Ứng dụng thực tế cao cấp" if is_vn else "Advanced Real-world Application",
            "description": self._create_smart_description(phase_books[2], "industry_advanced", subject, goal, is_vn),
            "books": [{"title": b['title'], "author": b['author'], "_id": b['_id']} for b in phase_books[2]],
            "milestones": self._create_milestones("industry_advanced", subject, is_vn)
        })
        
        return timeline

    
    def _create_smart_description(self, books, phase_type, subject, goal, is_vn):
        """Create intelligent, context-aware descriptions for each phase"""
        
        descriptions = {
            # BEGINNER LEVEL
            "beginner_intro": {
                "vn": f"Bắt đầu hành trình học {subject} từ con số 0. Làm quen với các khái niệm cơ bản, thuật ngữ quan trọng, và xây dựng nền tảng vững chắc. Học cách tư duy đúng đắn và tránh những sai lầm phổ biến của người mới.",
                "en": f"Start your {subject} journey from scratch. Learn fundamental concepts, key terminology, and build a solid foundation. Develop proper thinking patterns and avoid common beginner mistakes."
            },
            "core_learning": {
                "vn": f"Đào sâu vào kiến thức cốt lõi của {subject}. Thực hành các kỹ thuật quan trọng, làm bài tập thực tế, và bắt đầu xây dựng các mini-projects. Tập trung vào việc hiểu sâu thay vì học vẹt.",
                "en": f"Dive deep into core {subject} concepts. Practice essential techniques, work on real exercises, and start building mini-projects. Focus on deep understanding over memorization."
            },
            "practice": {
                "vn": f"Áp dụng kiến thức vào thực tế thông qua các dự án hands-on. Học cách debug, giải quyết vấn đề, và làm việc với các tools thực tế trong ngành {subject}.",
                "en": f"Apply knowledge through hands-on projects. Learn debugging, problem-solving, and working with real-world {subject} tools and workflows."
            },
            "portfolio_job": {
                "vn": f"Xây dựng portfolio ấn tượng với 2-3 dự án thực tế. Chuẩn bị CV, GitHub profile, và luyện tập phỏng vấn. Tham gia cộng đồng {subject} và networking với các chuyên gia trong ngành.",
                "en": f"Build impressive portfolio with 2-3 real projects. Prepare resume, GitHub profile, and practice interviews. Join {subject} communities and network with industry professionals."
            },
            "capstone": {
                "vn": f"Hoàn thiện một dự án lớn tổng hợp tất cả kiến thức đã học. Áp dụng best practices, viết documentation chi tiết, và học cách present dự án một cách chuyên nghiệp.",
                "en": f"Complete a comprehensive capstone project integrating all learned concepts. Apply best practices, write detailed documentation, and learn professional project presentation."
            },
            
            # INTERMEDIATE LEVEL
            "intermediate_review": {
                "vn": f"Ôn tập và củng cố kiến thức nền tảng {subject}. Lấp đầy các khoảng trống kiến thức, cập nhật với các best practices mới nhất, và chuẩn bị cho việc học các kỹ thuật nâng cao.",
                "en": f"Review and strengthen {subject} fundamentals. Fill knowledge gaps, update with latest best practices, and prepare for advanced techniques."
            },
            "advanced_concepts": {
                "vn": f"Học các kỹ thuật và concepts nâng cao trong {subject}. Tối ưu hóa performance, xử lý edge cases, và làm quen với design patterns phức tạp. Focus vào code quality và maintainability.",
                "en": f"Learn advanced {subject} techniques and concepts. Optimize performance, handle edge cases, and master complex design patterns. Focus on code quality and maintainability."
            },
            "specialization": {
                "vn": f"Chuyên sâu vào lĩnh vực cụ thể trong {subject}. Nghiên cứu các giải pháp enterprise-level, học từ real-world case studies, và phát triển expertise trong niche area của bạn.",
                "en": f"Specialize in specific {subject} domains. Study enterprise-level solutions, learn from real-world case studies, and develop expertise in your niche area."
            },
            "professional": {
                "vn": f"Làm việc trên các dự án production-ready. Áp dụng software engineering principles, CI/CD, testing strategies, và collaboration tools. Chuẩn bị cho vai trò senior level.",
                "en": f"Work on production-ready projects. Apply software engineering principles, CI/CD, testing strategies, and collaboration tools. Prepare for senior-level roles."
            },
            
            # ADVANCED LEVEL
            "mastery": {
                "vn": f"Đạt đến tầm master trong {subject}. Hiểu sâu về internal workings, performance tuning ở mức cao, và khả năng giải quyết các vấn đề phức tạp nhất. Đọc source code của các thư viện lớn.",
                "en": f"Achieve mastery in {subject}. Deep understanding of internal workings, expert-level performance tuning, and ability to solve the most complex problems. Read major library source codes."
            },
            "expert": {
                "vn": f"Nghiên cứu cutting-edge techniques và emerging trends trong {subject}. Đóng góp vào open-source projects, viết technical articles, và trở thành thought leader trong community.",
                "en": f"Research cutting-edge techniques and emerging trends in {subject}. Contribute to open-source, write technical articles, and become a thought leader in the community."
            },
            "industry_advanced": {
                "vn": f"Áp dụng {subject} vào giải quyết các vấn đề business phức tạp. System design, scalability, security ở production scale. Mentor junior developers và lead technical decisions.",
                "en": f"Apply {subject} to solve complex business problems. System design, scalability, security at production scale. Mentor juniors and lead technical decisions."
            }
        }
        
        # Get base description
        base_desc = descriptions.get(phase_type, {}).get("vn" if is_vn else "en", "")
        
        # Add book-specific context if books available
        if books and len(books) > 0:
            book_titles = [b['title'] for b in books[:2]]  # Top 2 books
            if is_vn:
                book_context = f" Tài liệu chính: {', '.join(book_titles)}."
            else:
                book_context = f" Key resources: {', '.join(book_titles)}."
            base_desc += book_context
        
        return base_desc
    
    def _create_milestones(self, phase_type, subject, is_vn):
        """Create achievement milestones for each phase"""
        
        milestones = {
            "beginner_intro": {
                "vn": ["Hiểu được các khái niệm cơ bản", "Hoàn thành 5+ bài tập nhỏ", "Đọc hiểu code đơn giản"],
                "en": ["Understand basic concepts", "Complete 5+ small exercises", "Read simple code"]
            },
            "core_learning": {
                "vn": ["Xây dựng 2-3 projects nhỏ", "Giải quyết problems độc lập", "Hiểu best practices"],
                "en": ["Build 2-3 small projects", "Solve problems independently", "Understand best practices"]
            },
            "practice": {
                "vn": ["Hoàn thành 1 project trung bình", "Debug hiệu quả", "Sử dụng tools chuyên nghiệp"],
                "en": ["Complete 1 medium project", "Debug effectively", "Use professional tools"]
            },
            "portfolio_job": {
                "vn": ["2-3 portfolio projects", "CV & LinkedIn profile hoàn chỉnh", "Pass mock interviews"],
                "en": ["2-3 portfolio projects", "Complete CV & LinkedIn", "Pass mock interviews"]
            },
            "capstone": {
                "vn": ["1 dự án lớn hoàn chỉnh", "Documentation đầy đủ", "Presentation skills"],
                "en": ["1 complete major project", "Full documentation", "Presentation skills"]
            },
            "intermediate_review": {
                "vn": ["Lấp đầy knowledge gaps", "Cập nhật best practices", "Sẵn sàng cho advanced topics"],
                "en": ["Fill knowledge gaps", "Update best practices", "Ready for advanced topics"]
            },
            "advanced_concepts": {
                "vn": ["Master design patterns", "Optimize performance", "Handle complex scenarios"],
                "en": ["Master design patterns", "Optimize performance", "Handle complex scenarios"]
            },
            "specialization": {
                "vn": ["Expert trong niche area", "Contribute to community", "Lead technical discussions"],
                "en": ["Expert in niche area", "Contribute to community", "Lead technical discussions"]
            },
            "professional": {
                "vn": ["Production-ready code", "CI/CD pipeline", "Team collaboration"],
                "en": ["Production-ready code", "CI/CD pipeline", "Team collaboration"]
            },
            "mastery": {
                "vn": ["Deep internal understanding", "Solve toughest problems", "Read library source"],
                "en": ["Deep internal understanding", "Solve toughest problems", "Read library source"]
            },
            "expert": {
                "vn": ["Cutting-edge research", "Open-source contributions", "Thought leadership"],
                "en": ["Cutting-edge research", "Open-source contributions", "Thought leadership"]
            },
            "industry_advanced": {
                "vn": ["System design", "Production scale", "Technical leadership"],
                "en": ["System design", "Production scale", "Technical leadership"]
            }
        }
        
        return milestones.get(phase_type, {}).get("vn" if is_vn else "en", [])

    # -------------------
    # Save & Load
    # -------------------
    def save_model(self, filepath='study_recommender_v2.pkl'):
        if not self.is_trained:
            raise ValueError("Model not trained.")
        model_data = {
            'vectorizer': self.vectorizer,
            'use_svd': self.use_svd,
            'svd': self.svd,
            'books_df': self.books_df,
            'raw_tfidf': self.raw_tfidf,
            'text_matrix': self.text_matrix,
            'is_trained': self.is_trained
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"✓ Model saved to: {filepath} | size: {os.path.getsize(filepath)/1024:.2f} KB")

    def load_model(self, filepath='study_recommender_v2.pkl'):
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            self.vectorizer = data['vectorizer']
            self.use_svd = data.get('use_svd', self.use_svd)
            self.svd = data.get('svd', self.svd)
            self.books_df = data['books_df']
            self.raw_tfidf = data.get('raw_tfidf', None)
            self.text_matrix = data.get('text_matrix', None)
            self.is_trained = data.get('is_trained', False)
            print(f"✓ Model loaded from: {filepath} | books: {len(self.books_df)}")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False

# -----------------------
# If run directly: example
# -----------------------
if __name__ == "__main__":
    print("="*60)
    print(" Study Recommender AI - v2 (Smart Timeline)")
    print("="*60)

    recommender = StudyRecommenderV2()

    # Example file paths (adjust to your environment)
    books_csv_path = 'E:/Work/Job/AI/AI/file_unique_3.csv'

    if not recommender.load_data_from_csv(books_csv_path):
        print("Exiting due to load error.")
        exit(1)

    recommender.train()

    test_input = {
        "subject": "Trung",
        "level": "Intermediate",
        "goal": "Học",
        "field": "Ngoại ngữ",
    }
    res = recommender.recommend(test_input, top_n=5)
    
    print("\n📚 Top recommended books:")
    for b in res['books']:
        print(f" - {b['title']} | {b['field']} | {b['level']} | score={b['relevance_score']}")
    
    print("\n📅 Generated Timeline:")
    for phase in res['timeline']:
        print(f"\n{phase['phase']}")
        print(f"  Duration: {phase['duration']}")
        print(f"  Focus: {phase['title']}")
        print(f"  Description: {phase['description']}")
        if phase.get('books'):
            print(f"  Books: {', '.join([b['title'] for b in phase['books']])}")
    
    recommender.save_model('study_recommender_v2.pkl')