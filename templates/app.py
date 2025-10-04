from flask import Flask, render_template, request, jsonify
from rag_chatbot import HealthcareRAGChatbot
import os

app = Flask(__name__)

# Initialize the chatbot
healthcare_chatbot = HealthcareRAGChatbot()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        question = data.get('question', '')
        
        if not question:
            return jsonify({'error': 'No question provided'}), 400
        
        # Get response from the chatbot
        result = healthcare_chatbot.get_response(question)
        
        # Format source documents for the response
        source_docs = []
        for doc in result.get('source_documents', []):
            source_docs.append({
                'metadata': {
                    'source': getattr(doc.metadata, 'source', 'Unknown'),
                    'page': getattr(doc.metadata, 'page', 0)
                }
            })
        
        return jsonify({
            'answer': result['answer'],
            'source_documents': source_docs
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    if not os.path.exists('templates'):
        os.makedirs('templates')
    
    # Move index.html to templates directory
    if os.path.exists('index.html'):
        import shutil
        shutil.move('index.html', 'templates/index.html')
    
    app.run(debug=True, port=5000)