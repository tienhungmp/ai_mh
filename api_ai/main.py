from training_model import StudyRecommenderV2

# Khởi tạo recommender
recommender = StudyRecommenderV2()

# Load model đã train
recommender.load_model('study_recommender_v2.pkl')

# Sử dụng ngay
user_input = {
    "subject": "Tiếng Trung",
    "level": "Beginner",
    "goal": "Học Thêm",
    "field": "Ngoại ngữ",
    "userId": "user123",
    "userName": "Nguyễn Văn A"
}

# Lấy recommendations
result = recommender.recommend(user_input, top_n=5)

# In kết quả
print("📚 Recommended Books:")
for book in result['books']:
    print(f"  {book['rank']}. {book['title']} - Score: {book['relevance_score']}")

print("\n📅 Generated Timeline:")
for phase in result['timeline']:
    print(f"\n{phase['phase']}")
    print(f"  Duration: {phase['duration']}")
    print(f"  Focus: {phase['title']}")
    print(f"  Description: {phase['description']}")
    if phase.get('books'):
        print(f"  Books: {', '.join([b['title'] for b in phase['books']])}")