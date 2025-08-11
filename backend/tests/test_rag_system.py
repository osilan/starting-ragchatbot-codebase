import pytest
from unittest.mock import Mock, patch, MagicMock
from rag_system import RAGSystem
from ai_generator import AIGenerator
from search_tools import CourseSearchTool, CourseOutlineTool, ToolManager
from session_manager import SessionManager
from vector_store import VectorStore, SearchResults
from document_processor import DocumentProcessor
from config import Config
from conftest import (
    create_anthropic_tool_response,
    create_anthropic_text_response,
    create_mock_search_results
)


@pytest.fixture
def mock_config():
    """Mock configuration for testing"""
    config = Mock(spec=Config)
    config.CHUNK_SIZE = 800
    config.CHUNK_OVERLAP = 100
    config.CHROMA_PATH = "./test_chroma_db"
    config.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    config.MAX_RESULTS = 5
    config.ANTHROPIC_API_KEY = "test_key"
    config.ANTHROPIC_MODEL = "claude-sonnet-4"
    config.MAX_HISTORY = 2
    return config


@pytest.fixture
def rag_system_with_mocks(mock_config):
    """RAG system with all dependencies mocked"""
    with patch('rag_system.DocumentProcessor') as mock_doc_proc, \
         patch('rag_system.VectorStore') as mock_vector_store, \
         patch('rag_system.AIGenerator') as mock_ai_gen, \
         patch('rag_system.SessionManager') as mock_session_mgr:
        
        # Setup mock instances
        mock_vector_store_instance = Mock(spec=VectorStore)
        mock_vector_store.return_value = mock_vector_store_instance
        
        mock_ai_gen_instance = Mock(spec=AIGenerator)
        mock_ai_gen.return_value = mock_ai_gen_instance
        
        mock_session_mgr_instance = Mock(spec=SessionManager)
        mock_session_mgr.return_value = mock_session_mgr_instance
        
        # Create RAG system
        rag_system = RAGSystem(mock_config)
        
        # Store mock references for easy access in tests
        rag_system.mock_vector_store = mock_vector_store_instance
        rag_system.mock_ai_generator = mock_ai_gen_instance  
        rag_system.mock_session_manager = mock_session_mgr_instance
        
        return rag_system


class TestRAGSystemEndToEnd:
    """End-to-end tests for the complete RAG system"""
    
    def test_query_content_search_full_flow(self, rag_system_with_mocks):
        """Test full flow for content search query"""
        # Setup mocks
        rag_system = rag_system_with_mocks
        
        # Mock AI response that uses search tool
        rag_system.mock_ai_generator.generate_response_with_sequential_tools.return_value = (
            "Machine learning algorithms are computational methods that learn patterns from data..."
        )
        
        # Mock search tool sources
        test_sources = [
            {"title": "ML Course - Lesson 3", "link": "https://example.com/lesson/3"},
            {"title": "ML Course - Lesson 4", "link": "https://example.com/lesson/4"}
        ]
        rag_system.tool_manager.get_last_sources = Mock(return_value=test_sources)
        
        # Mock session manager
        rag_system.mock_session_manager.get_conversation_history.return_value = None
        
        # Execute
        response, sources = rag_system.query("What are machine learning algorithms?")
        
        # Verify
        assert response == "Machine learning algorithms are computational methods that learn patterns from data..."
        assert sources == test_sources
        
        # Verify AI was called with correct parameters
        rag_system.mock_ai_generator.generate_response_with_sequential_tools.assert_called_once()
        call_args = rag_system.mock_ai_generator.generate_response_with_sequential_tools.call_args
        
        assert "What are machine learning algorithms?" in call_args[1]['query']
        assert call_args[1]['tools'] is not None  # Tools should be provided
        assert call_args[1]['tool_manager'] is not None
        
        # Verify session manager interaction (should NOT be called without session_id)
        rag_system.mock_session_manager.add_exchange.assert_not_called()
    
    def test_query_with_session_id_and_history(self, rag_system_with_mocks):
        """Test query with session ID and conversation history"""
        # Setup
        rag_system = rag_system_with_mocks
        session_id = "test_session_123"
        conversation_history = "User: What is deep learning?\nAI: Deep learning is a subset of machine learning..."
        
        # Mock session manager
        rag_system.mock_session_manager.get_conversation_history.return_value = conversation_history
        
        # Mock AI response
        rag_system.mock_ai_generator.generate_response_with_sequential_tools.return_value = (
            "Building on our previous discussion, neural networks use layers of interconnected nodes..."
        )
        
        # Mock sources
        rag_system.tool_manager.get_last_sources = Mock(return_value=[])
        
        # Execute
        response, sources = rag_system.query(
            "Can you tell me more about neural networks?",
            session_id=session_id
        )
        
        # Verify
        assert "Building on our previous discussion" in response
        
        # Verify session manager was used correctly
        rag_system.mock_session_manager.get_conversation_history.assert_called_once_with(session_id)
        rag_system.mock_session_manager.add_exchange.assert_called_once_with(
            session_id,
            "Can you tell me more about neural networks?",
            response
        )
        
        # Verify conversation history was passed to AI
        call_args = rag_system.mock_ai_generator.generate_response_with_sequential_tools.call_args
        assert call_args[1]['conversation_history'] == conversation_history
    
    def test_query_general_knowledge_no_tools(self, rag_system_with_mocks):
        """Test general knowledge query that shouldn't use tools"""
        # Setup
        rag_system = rag_system_with_mocks
        
        # Mock AI response for general knowledge
        rag_system.mock_ai_generator.generate_response_with_sequential_tools.return_value = (
            "Python is a high-level programming language known for its simplicity and readability."
        )
        
        # Mock empty sources (no tools used)
        rag_system.tool_manager.get_last_sources = Mock(return_value=[])
        
        # Execute
        response, sources = rag_system.query("What is Python programming language?")
        
        # Verify
        assert "Python is a high-level programming language" in response
        assert sources == []
        
        # Verify AI was still called with tools available (AI decides not to use them)
        call_args = rag_system.mock_ai_generator.generate_response_with_sequential_tools.call_args
        assert call_args[1]['tools'] is not None
    
    def test_query_course_outline_request(self, rag_system_with_mocks):
        """Test query requesting course outline"""
        # Setup
        rag_system = rag_system_with_mocks
        
        # Mock AI response for course outline
        rag_system.mock_ai_generator.generate_response_with_sequential_tools.return_value = (
            "**Course Title:** Machine Learning Fundamentals\n"
            "**Course Link:** https://example.com/ml-course\n"
            "**Number of Lessons:** 10\n\n"
            "**Lessons:**\n1. Introduction to ML\n2. Supervised Learning\n..."
        )
        
        # Mock outline tool sources
        outline_sources = [
            {"title": "Machine Learning Fundamentals - Course Outline", "link": "https://example.com/ml-course"}
        ]
        rag_system.tool_manager.get_last_sources = Mock(return_value=outline_sources)
        
        # Execute
        response, sources = rag_system.query("What's in the machine learning course?")
        
        # Verify
        assert "Course Title:" in response
        assert "Number of Lessons:" in response
        assert sources == outline_sources
    
    def test_query_error_handling_ai_generator_failure(self, rag_system_with_mocks):
        """Test error handling when AI generator fails"""
        # Setup
        rag_system = rag_system_with_mocks
        
        # Mock AI generator to raise exception
        rag_system.mock_ai_generator.generate_response_with_sequential_tools.side_effect = Exception("API error")
        
        # Execute and verify exception is raised
        with pytest.raises(Exception) as exc_info:
            rag_system.query("Test question")
        
        assert "API error" in str(exc_info.value)
    
    def test_query_source_reset_after_retrieval(self, rag_system_with_mocks):
        """Test that sources are reset after being retrieved"""
        # Setup
        rag_system = rag_system_with_mocks
        
        # Mock AI response
        rag_system.mock_ai_generator.generate_response_with_sequential_tools.return_value = "Test response"
        
        # Mock sources that should be reset
        test_sources = [{"title": "Test Source", "link": "http://test.com"}]
        rag_system.tool_manager.get_last_sources = Mock(return_value=test_sources)
        rag_system.tool_manager.reset_sources = Mock()
        
        # Execute
        response, sources = rag_system.query("Test question")
        
        # Verify
        assert sources == test_sources
        
        # Verify sources were reset after retrieval
        rag_system.tool_manager.get_last_sources.assert_called_once()
        rag_system.tool_manager.reset_sources.assert_called_once()
    
    def test_query_without_session_id(self, rag_system_with_mocks):
        """Test query without session ID (no conversation history)"""
        # Setup
        rag_system = rag_system_with_mocks
        
        # Mock AI response
        rag_system.mock_ai_generator.generate_response_with_sequential_tools.return_value = "Test response without history"
        rag_system.tool_manager.get_last_sources = Mock(return_value=[])
        
        # Execute
        response, sources = rag_system.query("Test question")
        
        # Verify
        assert response == "Test response without history"
        
        # Verify session manager was not used for history retrieval
        rag_system.mock_session_manager.get_conversation_history.assert_not_called()
        rag_system.mock_session_manager.add_exchange.assert_not_called()
        
        # Verify AI was called without conversation history
        call_args = rag_system.mock_ai_generator.generate_response_with_sequential_tools.call_args
        assert call_args[1]['conversation_history'] is None


@pytest.fixture
def rag_system_for_documents(mock_config):
    """RAG system for testing document operations"""
    with patch('rag_system.DocumentProcessor') as mock_doc_proc, \
         patch('rag_system.VectorStore') as mock_vector_store, \
         patch('rag_system.AIGenerator') as mock_ai_gen, \
         patch('rag_system.SessionManager') as mock_session_mgr:
        
        # Setup mock instances
        mock_vector_store_instance = Mock()
        mock_vector_store.return_value = mock_vector_store_instance
        
        mock_doc_proc_instance = Mock()
        mock_doc_proc.return_value = mock_doc_proc_instance
        
        rag_system = RAGSystem(mock_config)
        rag_system.mock_vector_store = mock_vector_store_instance
        rag_system.mock_document_processor = mock_doc_proc_instance
        
        return rag_system


class TestRAGSystemCourseManagement:
    """Test RAG system course document management functionality"""
    
    def test_add_course_document_success(self, rag_system_for_documents, sample_course):
        """Test successful addition of course document"""
        # Setup
        rag_system = rag_system_for_documents
        file_path = "/path/to/course.txt"
        
        # Mock document processor response
        from models import CourseChunk
        mock_chunks = [
            CourseChunk(
                content="Sample course content",
                course_title=sample_course.title,
                lesson_number=1,
                chunk_index=0
            )
        ]
        rag_system.mock_document_processor.process_course_document.return_value = (
            sample_course, mock_chunks
        )
        
        # Execute
        course, chunk_count = rag_system.add_course_document(file_path)
        
        # Verify
        assert course.title == sample_course.title
        assert chunk_count == 1
        
        # Verify vector store operations
        rag_system.mock_vector_store.add_course_metadata.assert_called_once_with(sample_course)
        rag_system.mock_vector_store.add_course_content.assert_called_once_with(mock_chunks)
    
    def test_add_course_document_error_handling(self, rag_system_for_documents):
        """Test error handling in document addition"""
        # Setup
        rag_system = rag_system_for_documents
        file_path = "/invalid/path.txt"
        
        # Mock document processor to raise exception
        rag_system.mock_document_processor.process_course_document.side_effect = (
            FileNotFoundError("File not found")
        )
        
        # Execute
        course, chunk_count = rag_system.add_course_document(file_path)
        
        # Verify
        assert course is None
        assert chunk_count == 0


class TestRAGSystemAnalytics:
    """Test RAG system analytics functionality"""
    
    def test_get_course_analytics(self, rag_system_with_mocks):
        """Test course analytics retrieval"""
        # Setup
        rag_system = rag_system_with_mocks
        
        # Mock vector store responses
        rag_system.mock_vector_store.get_course_count.return_value = 5
        rag_system.mock_vector_store.get_existing_course_titles.return_value = [
            "Machine Learning", "Deep Learning", "Python Basics", "Data Science", "AI Ethics"
        ]
        
        # Execute
        analytics = rag_system.get_course_analytics()
        
        # Verify
        assert analytics["total_courses"] == 5
        assert len(analytics["course_titles"]) == 5
        assert "Machine Learning" in analytics["course_titles"]
        assert "Deep Learning" in analytics["course_titles"]


class TestRAGSystemRealIntegration:
    """Integration tests with real components (minimal mocking)"""
    
    def test_tool_manager_registration(self):
        """Test that tools are properly registered in ToolManager"""
        # Create minimal config
        config = Config()
        config.ANTHROPIC_API_KEY = "test_key"
        
        with patch('rag_system.VectorStore'), \
             patch('rag_system.AIGenerator'), \
             patch('rag_system.SessionManager'), \
             patch('rag_system.DocumentProcessor'):
            
            # Create RAG system (dependencies mocked, but tool registration is real)
            rag_system = RAGSystem(config)
            
            # Verify tools are registered
            tool_definitions = rag_system.tool_manager.get_tool_definitions()
            
            # Should have both search and outline tools
            assert len(tool_definitions) == 2
            
            tool_names = [tool["name"] for tool in tool_definitions]
            assert "search_course_content" in tool_names
            assert "get_course_outline" in tool_names
    
    def test_search_tool_vector_store_connection(self):
        """Test that CourseSearchTool is properly connected to VectorStore"""
        # Create minimal config
        config = Config()
        config.ANTHROPIC_API_KEY = "test_key"
        
        with patch('rag_system.VectorStore') as mock_vs_class, \
             patch('rag_system.AIGenerator'), \
             patch('rag_system.SessionManager'), \
             patch('rag_system.DocumentProcessor'):
            
            # Setup mock vector store instance
            mock_vector_store = Mock()
            mock_vs_class.return_value = mock_vector_store
            
            # Create RAG system
            rag_system = RAGSystem(config)
            
            # Verify search tool has reference to vector store
            assert rag_system.search_tool.store == mock_vector_store
            assert rag_system.outline_tool.store == mock_vector_store