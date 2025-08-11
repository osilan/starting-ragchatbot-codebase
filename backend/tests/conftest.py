import os
import sys
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, Mock

import pytest

# Add parent directory to path so we can import backend modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_generator import AIGenerator
from config import Config
from models import Course, CourseChunk, Lesson
from rag_system import RAGSystem
from search_tools import CourseSearchTool, ToolManager
from vector_store import SearchResults, VectorStore


# Sample test data
@pytest.fixture
def sample_course():
    """Sample course for testing"""
    return Course(
        title="Building Towards Computer Use with Anthropic",
        course_link="https://www.deeplearning.ai/short-courses/building-toward-computer-use-with-anthropic/",
        instructor="Colt Steele",
        lessons=[
            Lesson(
                lesson_number=1,
                title="Introduction",
                lesson_link="https://learn.deeplearning.ai/courses/building-toward-computer-use-with-anthropic/lesson/a6k0z/introduction",
            ),
            Lesson(
                lesson_number=2,
                title="Building Agents",
                lesson_link="https://learn.deeplearning.ai/courses/building-toward-computer-use-with-anthropic/lesson/abc123/building-agents",
            ),
        ],
    )


@pytest.fixture
def sample_search_results():
    """Sample search results for testing"""
    return SearchResults(
        documents=[
            "Welcome to Building Toward Computer Use with Anthropic. Built in partnership with Anthropic and taught by Colt Steele.",
            "That is, it can look at the screen, a computer usually running in a virtual machine, take a screenshot and generate mouse clicks.",
        ],
        metadata=[
            {
                "course_title": "Building Towards Computer Use with Anthropic",
                "lesson_number": 1,
                "chunk_index": 0,
            },
            {
                "course_title": "Building Towards Computer Use with Anthropic",
                "lesson_number": 1,
                "chunk_index": 1,
            },
        ],
        distances=[0.2, 0.3],
    )


@pytest.fixture
def empty_search_results():
    """Empty search results for testing"""
    return SearchResults(documents=[], metadata=[], distances=[])


@pytest.fixture
def error_search_results():
    """Error search results for testing"""
    return SearchResults.empty("Database connection error")


@pytest.fixture
def mock_vector_store():
    """Mock VectorStore for testing"""
    mock = Mock(spec=VectorStore)
    mock.search.return_value = SearchResults(
        documents=["Sample content from course"],
        metadata=[
            {"course_title": "Test Course", "lesson_number": 1, "chunk_index": 0}
        ],
        distances=[0.1],
    )
    mock.get_lesson_link.return_value = "https://example.com/lesson/1"
    mock._resolve_course_name.return_value = "Test Course"
    mock.get_all_courses_metadata.return_value = []
    return mock


@pytest.fixture
def course_search_tool(mock_vector_store):
    """CourseSearchTool instance with mock vector store"""
    return CourseSearchTool(mock_vector_store)


@pytest.fixture
def mock_anthropic_client():
    """Mock Anthropic client for testing AI responses"""
    mock_client = Mock()
    # Don't set side_effect here - let individual tests configure as needed
    return mock_client


@pytest.fixture
def mock_ai_generator():
    """Mock AIGenerator for testing"""
    mock = Mock(spec=AIGenerator)
    mock.generate_response.return_value = "This is a test AI response"
    return mock


@pytest.fixture
def ai_generator_with_mock_client(mock_anthropic_client):
    """AIGenerator with mocked Anthropic client"""
    ai_gen = AIGenerator(api_key="test_key", model="claude-sonnet-4")
    ai_gen.client = mock_anthropic_client
    return ai_gen


@pytest.fixture
def tool_manager_with_search_tool(course_search_tool):
    """ToolManager with registered CourseSearchTool"""
    manager = ToolManager()
    manager.register_tool(course_search_tool)
    return manager


@pytest.fixture
def test_config():
    """Test configuration"""
    config = Config()
    config.ANTHROPIC_API_KEY = "test_key"
    config.CHROMA_PATH = "./test_chroma_db"
    config.MAX_RESULTS = 3
    return config


@pytest.fixture
def mock_rag_system():
    """Mock RAG system for end-to-end testing"""
    mock = Mock(spec=RAGSystem)
    mock.query.return_value = (
        "Test response",
        [{"title": "Test Course", "link": "http://example.com"}],
    )
    return mock


# Utility functions for creating test data
def create_mock_search_results(
    documents: List[str],
    course_title: str = "Test Course",
    lesson_numbers: List[int] = None,
) -> SearchResults:
    """Helper function to create mock search results"""
    if lesson_numbers is None:
        lesson_numbers = [1] * len(documents)

    metadata = []
    for i, lesson_num in enumerate(lesson_numbers):
        metadata.append(
            {
                "course_title": course_title,
                "lesson_number": lesson_num,
                "chunk_index": i,
            }
        )

    return SearchResults(
        documents=documents,
        metadata=metadata,
        distances=[0.1 + i * 0.1 for i in range(len(documents))],
    )


def create_anthropic_tool_response(tool_name: str, **tool_inputs):
    """Helper function to create mock Anthropic tool response"""
    mock_response = Mock()
    mock_response.stop_reason = "tool_use"

    mock_tool_block = Mock()
    mock_tool_block.type = "tool_use"
    mock_tool_block.name = tool_name
    mock_tool_block.id = "tool_call_123"
    mock_tool_block.input = tool_inputs

    mock_response.content = [mock_tool_block]
    return mock_response


def create_anthropic_text_response(text: str):
    """Helper function to create mock Anthropic text response"""
    mock_response = Mock()
    mock_response.stop_reason = "end_turn"
    mock_response.content = [Mock(text=text)]
    return mock_response


@pytest.fixture
def cleanup_test_db():
    """Cleanup any test database files after tests"""
    yield
    # Cleanup code would go here if needed
    pass
