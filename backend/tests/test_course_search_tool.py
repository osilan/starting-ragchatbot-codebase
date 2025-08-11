from unittest.mock import Mock, patch

import pytest
from conftest import create_mock_search_results
from search_tools import CourseSearchTool
from vector_store import SearchResults


class TestCourseSearchToolExecute:
    """Test suite for CourseSearchTool.execute() method"""

    def test_execute_basic_query_success(self, course_search_tool, mock_vector_store):
        """Test basic query execution without filters"""
        # Setup
        test_query = "machine learning basics"
        expected_results = create_mock_search_results(
            documents=[
                "Machine learning is a subset of AI",
                "Deep learning uses neural networks",
            ],
            course_title="AI Fundamentals",
            lesson_numbers=[1, 2],
        )
        mock_vector_store.search.return_value = expected_results
        mock_vector_store.get_lesson_link.side_effect = [
            "https://example.com/lesson/1",
            "https://example.com/lesson/2",
        ]

        # Execute
        result = course_search_tool.execute(test_query)

        # Verify
        mock_vector_store.search.assert_called_once_with(
            query=test_query, course_name=None, lesson_number=None
        )

        assert "[AI Fundamentals - Lesson 1]" in result
        assert "Machine learning is a subset of AI" in result
        assert "[AI Fundamentals - Lesson 2]" in result
        assert "Deep learning uses neural networks" in result

        # Check sources tracking
        assert len(course_search_tool.last_sources) == 2
        assert (
            course_search_tool.last_sources[0]["title"] == "AI Fundamentals - Lesson 1"
        )
        assert (
            course_search_tool.last_sources[0]["link"] == "https://example.com/lesson/1"
        )

    def test_execute_with_course_name_filter(
        self, course_search_tool, mock_vector_store
    ):
        """Test query execution with course name filter"""
        # Setup
        test_query = "neural networks"
        course_name = "Deep Learning"
        expected_results = create_mock_search_results(
            documents=["Neural networks are inspired by biological neurons"],
            course_title="Deep Learning Course",
            lesson_numbers=[3],
        )
        mock_vector_store.search.return_value = expected_results
        mock_vector_store.get_lesson_link.return_value = "https://example.com/lesson/3"

        # Execute
        result = course_search_tool.execute(test_query, course_name=course_name)

        # Verify
        mock_vector_store.search.assert_called_once_with(
            query=test_query, course_name=course_name, lesson_number=None
        )

        assert "[Deep Learning Course - Lesson 3]" in result
        assert "Neural networks are inspired by biological neurons" in result
        assert len(course_search_tool.last_sources) == 1

    def test_execute_with_lesson_number_filter(
        self, course_search_tool, mock_vector_store
    ):
        """Test query execution with lesson number filter"""
        # Setup
        test_query = "gradient descent"
        lesson_number = 5
        expected_results = create_mock_search_results(
            documents=["Gradient descent is an optimization algorithm"],
            course_title="Machine Learning",
            lesson_numbers=[5],
        )
        mock_vector_store.search.return_value = expected_results
        mock_vector_store.get_lesson_link.return_value = "https://example.com/lesson/5"

        # Execute
        result = course_search_tool.execute(test_query, lesson_number=lesson_number)

        # Verify
        mock_vector_store.search.assert_called_once_with(
            query=test_query, course_name=None, lesson_number=lesson_number
        )

        assert "[Machine Learning - Lesson 5]" in result
        assert "Gradient descent is an optimization algorithm" in result

    def test_execute_with_both_filters(self, course_search_tool, mock_vector_store):
        """Test query execution with both course name and lesson number filters"""
        # Setup
        test_query = "backpropagation"
        course_name = "Neural Networks"
        lesson_number = 4
        expected_results = create_mock_search_results(
            documents=["Backpropagation is used to train neural networks"],
            course_title="Neural Networks Course",
            lesson_numbers=[4],
        )
        mock_vector_store.search.return_value = expected_results
        mock_vector_store.get_lesson_link.return_value = "https://example.com/lesson/4"

        # Execute
        result = course_search_tool.execute(
            test_query, course_name=course_name, lesson_number=lesson_number
        )

        # Verify
        mock_vector_store.search.assert_called_once_with(
            query=test_query, course_name=course_name, lesson_number=lesson_number
        )

        assert "[Neural Networks Course - Lesson 4]" in result
        assert "Backpropagation is used to train neural networks" in result

    def test_execute_empty_results_no_filters(
        self, course_search_tool, mock_vector_store
    ):
        """Test handling of empty search results without filters"""
        # Setup
        test_query = "nonexistent topic"
        mock_vector_store.search.return_value = SearchResults(
            documents=[], metadata=[], distances=[]
        )

        # Execute
        result = course_search_tool.execute(test_query)

        # Verify
        assert result == "No relevant content found."
        assert len(course_search_tool.last_sources) == 0

    def test_execute_empty_results_with_course_filter(
        self, course_search_tool, mock_vector_store
    ):
        """Test handling of empty search results with course filter"""
        # Setup
        test_query = "nonexistent topic"
        course_name = "Nonexistent Course"
        mock_vector_store.search.return_value = SearchResults(
            documents=[], metadata=[], distances=[]
        )

        # Execute
        result = course_search_tool.execute(test_query, course_name=course_name)

        # Verify
        assert result == "No relevant content found in course 'Nonexistent Course'."
        assert len(course_search_tool.last_sources) == 0

    def test_execute_empty_results_with_lesson_filter(
        self, course_search_tool, mock_vector_store
    ):
        """Test handling of empty search results with lesson filter"""
        # Setup
        test_query = "nonexistent topic"
        lesson_number = 999
        mock_vector_store.search.return_value = SearchResults(
            documents=[], metadata=[], distances=[]
        )

        # Execute
        result = course_search_tool.execute(test_query, lesson_number=lesson_number)

        # Verify
        assert result == "No relevant content found in lesson 999."
        assert len(course_search_tool.last_sources) == 0

    def test_execute_empty_results_with_both_filters(
        self, course_search_tool, mock_vector_store
    ):
        """Test handling of empty search results with both filters"""
        # Setup
        test_query = "nonexistent topic"
        course_name = "Nonexistent Course"
        lesson_number = 999
        mock_vector_store.search.return_value = SearchResults(
            documents=[], metadata=[], distances=[]
        )

        # Execute
        result = course_search_tool.execute(
            test_query, course_name=course_name, lesson_number=lesson_number
        )

        # Verify
        assert (
            result
            == "No relevant content found in course 'Nonexistent Course' in lesson 999."
        )
        assert len(course_search_tool.last_sources) == 0

    def test_execute_error_handling(self, course_search_tool, mock_vector_store):
        """Test error handling from vector store"""
        # Setup
        test_query = "any query"
        error_message = "Database connection failed"
        mock_vector_store.search.return_value = SearchResults.empty(error_message)

        # Execute
        result = course_search_tool.execute(test_query)

        # Verify
        assert result == error_message
        assert len(course_search_tool.last_sources) == 0

    def test_execute_sources_without_lesson_links(
        self, course_search_tool, mock_vector_store
    ):
        """Test source tracking when lesson links are not available"""
        # Setup
        test_query = "test query"
        expected_results = create_mock_search_results(
            documents=["Test content without lesson link"],
            course_title="Test Course",
            lesson_numbers=[1],
        )
        mock_vector_store.search.return_value = expected_results
        mock_vector_store.get_lesson_link.return_value = (
            None  # No lesson link available
        )

        # Execute
        result = course_search_tool.execute(test_query)

        # Verify
        assert len(course_search_tool.last_sources) == 1
        assert course_search_tool.last_sources[0]["title"] == "Test Course - Lesson 1"
        assert course_search_tool.last_sources[0]["link"] is None

    def test_execute_multiple_chunks_same_lesson(
        self, course_search_tool, mock_vector_store
    ):
        """Test handling multiple chunks from the same lesson"""
        # Setup
        test_query = "comprehensive topic"
        expected_results = create_mock_search_results(
            documents=[
                "First chunk about the topic",
                "Second chunk with more details",
                "Third chunk with examples",
            ],
            course_title="Comprehensive Course",
            lesson_numbers=[2, 2, 2],  # All from same lesson
        )
        mock_vector_store.search.return_value = expected_results
        mock_vector_store.get_lesson_link.return_value = "https://example.com/lesson/2"

        # Execute
        result = course_search_tool.execute(test_query)

        # Verify
        assert result.count("[Comprehensive Course - Lesson 2]") == 3
        assert "First chunk about the topic" in result
        assert "Second chunk with more details" in result
        assert "Third chunk with examples" in result
        assert len(course_search_tool.last_sources) == 3

    def test_execute_missing_metadata_fields(
        self, course_search_tool, mock_vector_store
    ):
        """Test handling of missing metadata fields"""
        # Setup
        test_query = "test query"
        results = SearchResults(
            documents=["Content with missing metadata"],
            metadata=[{"chunk_index": 0}],  # Missing course_title and lesson_number
            distances=[0.1],
        )
        mock_vector_store.search.return_value = results

        # Execute
        result = course_search_tool.execute(test_query)

        # Verify
        assert "[unknown]" in result
        assert "Content with missing metadata" in result
        assert len(course_search_tool.last_sources) == 1
        assert course_search_tool.last_sources[0]["title"] == "unknown"

    def test_execute_lesson_number_none_in_metadata(
        self, course_search_tool, mock_vector_store
    ):
        """Test handling when lesson_number is None in metadata"""
        # Setup
        test_query = "test query"
        results = SearchResults(
            documents=["Content without specific lesson"],
            metadata=[
                {
                    "course_title": "General Course",
                    "lesson_number": None,
                    "chunk_index": 0,
                }
            ],
            distances=[0.1],
        )
        mock_vector_store.search.return_value = results
        mock_vector_store.get_lesson_link.return_value = None

        # Execute
        result = course_search_tool.execute(test_query)

        # Verify
        assert "[General Course]" in result
        assert (
            "General Course - Lesson" not in result
        )  # Should not include lesson number
        assert len(course_search_tool.last_sources) == 1
        assert course_search_tool.last_sources[0]["title"] == "General Course"


class TestCourseSearchToolFormatResults:
    """Test suite for CourseSearchTool._format_results() method"""

    def test_format_results_with_lesson_links(
        self, course_search_tool, mock_vector_store
    ):
        """Test result formatting with lesson links"""
        # Setup
        results = create_mock_search_results(
            documents=["First content", "Second content"],
            course_title="Test Course",
            lesson_numbers=[1, 2],
        )
        mock_vector_store.get_lesson_link.side_effect = [
            "https://example.com/lesson/1",
            "https://example.com/lesson/2",
        ]

        # Execute
        formatted = course_search_tool._format_results(results)

        # Verify
        lines = formatted.split("\n\n")
        assert len(lines) == 2
        assert lines[0] == "[Test Course - Lesson 1]\nFirst content"
        assert lines[1] == "[Test Course - Lesson 2]\nSecond content"

        # Check sources
        assert len(course_search_tool.last_sources) == 2
        assert (
            course_search_tool.last_sources[0]["link"] == "https://example.com/lesson/1"
        )
        assert (
            course_search_tool.last_sources[1]["link"] == "https://example.com/lesson/2"
        )


class TestCourseSearchToolToolDefinition:
    """Test suite for CourseSearchTool tool definition"""

    def test_get_tool_definition_structure(self, course_search_tool):
        """Test that tool definition has correct structure"""
        definition = course_search_tool.get_tool_definition()

        # Verify basic structure
        assert "name" in definition
        assert "description" in definition
        assert "input_schema" in definition

        # Verify tool name
        assert definition["name"] == "search_course_content"

        # Verify schema structure
        schema = definition["input_schema"]
        assert schema["type"] == "object"
        assert "properties" in schema
        assert "required" in schema

        # Verify required fields
        assert schema["required"] == ["query"]

        # Verify properties
        properties = schema["properties"]
        assert "query" in properties
        assert "course_name" in properties
        assert "lesson_number" in properties

        # Verify property types
        assert properties["query"]["type"] == "string"
        assert properties["course_name"]["type"] == "string"
        assert properties["lesson_number"]["type"] == "integer"
