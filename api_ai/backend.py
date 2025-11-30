"""
Flask API để serve Study Recommender Model
Install: pip install flask flask-cors
Run: python app.py
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import sys
import os

# Import model class (adjust path nếu cần)
from training_model import StudyRecommenderV2

app = Flask(__name__)
CORS(app)  # Enable CORS cho frontend

# Load model khi khởi động server
print("🔄 Loading model...")
recommender = StudyRecommenderV2()
MODEL_PATH = 'study_recommender_v2.pkl'

if not os.path.exists(MODEL_PATH):
    print(f"❌ Model file not found: {MODEL_PATH}")
    sys.exit(1)

if not recommender.load_model(MODEL_PATH):
    print("❌ Failed to load model")
    sys.exit(1)

print("✅ Model loaded successfully!")

# ==================== ENDPOINTS ====================

@app.route('/health', methods=['GET'])
def health_check():
    """Check if API is running"""
    return jsonify({
        "status": "healthy",
        "model_loaded": recommender.is_trained,
        "total_books": len(recommender.books_df) if recommender.books_df is not None else 0
    })

@app.route('/recommend', methods=['POST'])
def get_recommendations():
    """
    Main recommendation endpoint
    
    Request body example:
    {
        "subject": "Python Programming",
        "level": "Beginner",
        "goal": "Tìm việc",
        "field": "Programming",
        "userId": "user123",
        "userName": "Nguyễn Văn A"
    }
    """
    try:
        # Parse request
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['subject', 'level', 'goal', 'field']
        missing_fields = [f for f in required_fields if f not in data]
        
        if missing_fields:
            return jsonify({
                "error": "Missing required fields",
                "missing": missing_fields
            }), 400
        
        # Get recommendations
        top_n = data.get('top_n', 5)
        weights = data.get('weights', None)  # Optional custom weights
        
        result = recommender.recommend(
            user_input=data,
            top_n=top_n,
            weights=weights
        )
        
        return jsonify({
            "success": True,
            "data": result
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/books', methods=['GET'])
def get_all_books():
    """Get all books in database"""
    try:
        # Get pagination params
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 20))
        
        # Get filters
        field = request.args.get('field', None)
        level = request.args.get('level', None)
        
        # Filter dataframe
        df = recommender.books_df.copy()
        
        if field:
            df = df[df['field'].str.contains(field, case=False, na=False)]
        
        if level:
            df = df[df['level'].str.contains(level, case=False, na=False)]
        
        # Pagination
        start_idx = (page - 1) * per_page
        end_idx = start_idx + per_page
        
        books = df.iloc[start_idx:end_idx].to_dict('records')
        
        return jsonify({
            "success": True,
            "data": {
                "books": books,
                "total": len(df),
                "page": page,
                "per_page": per_page,
                "total_pages": (len(df) + per_page - 1) // per_page
            }
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/search', methods=['GET'])
def search_books():
    """Search books by keyword"""
    try:
        query = request.args.get('q', '').strip()
        
        if not query:
            return jsonify({
                "error": "Query parameter 'q' is required"
            }), 400
        
        # Search in title, author, description
        df = recommender.books_df
        mask = (
            df['title'].str.contains(query, case=False, na=False) |
            df['author'].str.contains(query, case=False, na=False) |
            df['description'].str.contains(query, case=False, na=False)
        )
        
        results = df[mask].to_dict('records')
        
        return jsonify({
            "success": True,
            "query": query,
            "total_results": len(results),
            "data": results[:20]  # Limit to 20 results
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/stats', methods=['GET'])
def get_statistics():
    """Get dataset statistics"""
    try:
        df = recommender.books_df
        
        stats = {
            "total_books": len(df),
            "fields": df['field'].value_counts().to_dict(),
            "levels": df['level'].value_counts().to_dict(),
            "authors_count": df['author'].nunique(),
            "avg_description_length": df['description'].str.len().mean()
        }
        
        return jsonify({
            "success": True,
            "data": stats
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# ==================== RUN SERVER ====================

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Study Recommender API Server")
    print("="*60)
    print("\n📍 Available endpoints:")
    print("  GET  /health          - Health check")
    print("  POST /recommend       - Get recommendations")
    print("  GET  /books           - List all books (with pagination)")
    print("  GET  /search?q=...    - Search books")
    print("  GET  /stats           - Dataset statistics")
    print("\n🌐 Server starting at http://localhost:5036")
    print("="*60 + "\n")
    
    app.run(
        host='0.0.0.0',
        port=5036,
        debug=True  # Set False in production
    )