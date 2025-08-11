import pytest
from unittest.mock import Mock, patch, MagicMock
from ai_generator import AIGenerator
from search_tools import ToolManager, CourseSearchTool
from vector_store import SearchResults
from conftest import (
    create_anthropic_tool_response, 
    create_anthropic_text_response,
    create_mock_search_results
)


class TestAIGeneratorCourseSearchIntegration:
    """Integration tests for AIGenerator with CourseSearchTool"""
    
    def test_generate_response_calls_search_tool_correctly(
        self, 
        ai_generator_with_mock_client,
        tool_manager_with_search_tool,
        mock_vector_store
    ):
        """Test that AI correctly calls search tool with proper parameters"""
        # Setup mock responses
        tool_response = create_anthropic_tool_response(
            "search_course_content",
            query="machine learning algorithms",
            course_name="ML Course"
        )
        final_response = create_anthropic_text_response(
            "Machine learning algorithms are computational methods..."
        )
        
        ai_generator_with_mock_client.client.messages.create.side_effect = [
            tool_response,
            final_response
        ]
        
        # Setup vector store response
        search_results = create_mock_search_results(
            documents=["ML algorithms include supervised and unsupervised learning"],
            course_title="ML Course",
            lesson_numbers=[3]
        )
        mock_vector_store.search.return_value = search_results
        mock_vector_store.get_lesson_link.return_value = "https://example.com/lesson/3"
        
        # Execute
        response = ai_generator_with_mock_client.generate_response(
            query="What are machine learning algorithms?",
            tools=tool_manager_with_search_tool.get_tool_definitions(),
            tool_manager=tool_manager_with_search_tool
        )
        
        # Verify tool was called with correct parameters
        mock_vector_store.search.assert_called_once_with(
            query="machine learning algorithms",
            course_name="ML Course",
            lesson_number=None
        )
        
        # Verify final response
        assert response == "Machine learning algorithms are computational methods..."
        
        # Verify API was called twice (initial + final)
        assert ai_generator_with_mock_client.client.messages.create.call_count == 2
    
    def test_generate_response_with_lesson_filter(
        self,
        ai_generator_with_mock_client,
        tool_manager_with_search_tool,
        mock_vector_store
    ):
        """Test AI calling search tool with lesson number filter"""
        # Setup mock responses
        tool_response = create_anthropic_tool_response(
            "search_course_content",
            query="neural networks",
            course_name="Deep Learning",
            lesson_number=5
        )
        final_response = create_anthropic_text_response(
            "Neural networks are inspired by biological neurons..."
        )
        
        ai_generator_with_mock_client.client.messages.create.side_effect = [
            tool_response,
            final_response
        ]
        
        # Setup vector store response
        search_results = create_mock_search_results(
            documents=["Neural networks use interconnected nodes"],
            course_title="Deep Learning",
            lesson_numbers=[5]
        )
        mock_vector_store.search.return_value = search_results
        
        # Execute
        response = ai_generator_with_mock_client.generate_response(
            query="Tell me about neural networks in lesson 5 of deep learning course",
            tools=tool_manager_with_search_tool.get_tool_definitions(),
            tool_manager=tool_manager_with_search_tool
        )
        
        # Verify tool was called with lesson filter
        mock_vector_store.search.assert_called_once_with(
            query="neural networks",
            course_name="Deep Learning",
            lesson_number=5
        )
        
        assert response == "Neural networks are inspired by biological neurons..."
    
    def test_generate_response_no_tools_for_general_question(
        self,
        ai_generator_with_mock_client,
        tool_manager_with_search_tool
    ):
        """Test that AI doesn't use tools for general knowledge questions"""
        # Setup mock response without tool use
        direct_response = create_anthropic_text_response(
            "Machine learning is a branch of artificial intelligence..."
        )
        
        ai_generator_with_mock_client.client.messages.create.return_value = direct_response
        
        # Execute
        response = ai_generator_with_mock_client.generate_response(
            query="What is machine learning in general?",
            tools=tool_manager_with_search_tool.get_tool_definitions(),
            tool_manager=tool_manager_with_search_tool
        )
        
        # Verify only one API call was made (no tool execution)
        assert ai_generator_with_mock_client.client.messages.create.call_count == 1
        assert response == "Machine learning is a branch of artificial intelligence..."
    
    def test_generate_response_handles_tool_execution_error(
        self,
        ai_generator_with_mock_client,
        tool_manager_with_search_tool,
        mock_vector_store
    ):
        """Test handling of tool execution errors"""
        # Setup mock responses
        tool_response = create_anthropic_tool_response(
            "search_course_content",
            query="test query",
            course_name="Test Course"
        )
        final_response = create_anthropic_text_response(
            "I apologize, but I encountered an error while searching..."
        )
        
        ai_generator_with_mock_client.client.messages.create.side_effect = [
            tool_response,
            final_response
        ]
        
        # Setup vector store to return error
        error_results = SearchResults.empty("Database connection error")
        mock_vector_store.search.return_value = error_results
        
        # Execute
        response = ai_generator_with_mock_client.generate_response(
            query="Search for test content",
            tools=tool_manager_with_search_tool.get_tool_definitions(),
            tool_manager=tool_manager_with_search_tool
        )
        
        # Verify tool was called and error was handled
        mock_vector_store.search.assert_called_once()
        assert response == "I apologize, but I encountered an error while searching..."
    
    def test_generate_response_with_conversation_history(
        self,
        ai_generator_with_mock_client,
        tool_manager_with_search_tool,
        mock_vector_store
    ):
        """Test tool calling with conversation history"""
        # Setup mock responses
        tool_response = create_anthropic_tool_response(
            "search_course_content",
            query="more details about backpropagation"
        )
        final_response = create_anthropic_text_response(
            "Building on our previous discussion, backpropagation..."
        )
        
        ai_generator_with_mock_client.client.messages.create.side_effect = [
            tool_response,
            final_response
        ]
        
        # Setup vector store response
        search_results = create_mock_search_results(
            documents=["Backpropagation calculates gradients by chain rule"],
            course_title="Neural Networks",
            lesson_numbers=[4]
        )
        mock_vector_store.search.return_value = search_results
        
        # Execute with conversation history
        response = ai_generator_with_mock_client.generate_response(
            query="Can you tell me more about backpropagation?",
            conversation_history="User: What is gradient descent?\nAI: Gradient descent is an optimization algorithm...",
            tools=tool_manager_with_search_tool.get_tool_definitions(),
            tool_manager=tool_manager_with_search_tool
        )
        
        # Verify conversation history was included in API call
        first_call_args = ai_generator_with_mock_client.client.messages.create.call_args_list[0]
        system_content = first_call_args[1]['system']
        assert "Previous conversation:" in system_content
        assert "What is gradient descent?" in system_content
        
        assert response == "Building on our previous discussion, backpropagation..."
    
    def test_generate_response_multiple_tool_calls_in_single_response(
        self,
        ai_generator_with_mock_client,
        tool_manager_with_search_tool,
        mock_vector_store
    ):
        """Test handling when AI makes multiple tool calls (should be limited to one per prompt)"""
        # Setup mock response with multiple tool blocks
        mock_response = Mock()
        mock_response.stop_reason = "tool_use"
        
        # Create multiple tool use blocks
        tool_block_1 = Mock()
        tool_block_1.type = "tool_use"
        tool_block_1.name = "search_course_content"
        tool_block_1.id = "tool_1"
        tool_block_1.input = {"query": "first query"}
        
        tool_block_2 = Mock()
        tool_block_2.type = "tool_use"
        tool_block_2.name = "search_course_content"
        tool_block_2.id = "tool_2"
        tool_block_2.input = {"query": "second query"}
        
        mock_response.content = [tool_block_1, tool_block_2]
        
        final_response = create_anthropic_text_response(
            "Based on multiple searches, here's the comprehensive answer..."
        )
        
        ai_generator_with_mock_client.client.messages.create.side_effect = [
            mock_response,
            final_response
        ]
        
        # Setup vector store to handle both calls
        search_results = create_mock_search_results(
            documents=["Result from search"],
            course_title="Test Course"
        )
        mock_vector_store.search.return_value = search_results
        
        # Execute
        response = ai_generator_with_mock_client.generate_response(
            query="Complex question requiring multiple searches",
            tools=tool_manager_with_search_tool.get_tool_definitions(),
            tool_manager=tool_manager_with_search_tool
        )
        
        # Verify both tools were executed
        assert mock_vector_store.search.call_count == 2
        assert response == "Based on multiple searches, here's the comprehensive answer..."
    
    def test_tool_manager_integration_unknown_tool(
        self,
        ai_generator_with_mock_client,
        tool_manager_with_search_tool
    ):
        """Test handling when AI tries to call unknown tool"""
        # Setup mock response with unknown tool
        tool_response = create_anthropic_tool_response(
            "unknown_tool",
            some_param="test"
        )
        final_response = create_anthropic_text_response(
            "I apologize for the confusion..."
        )
        
        ai_generator_with_mock_client.client.messages.create.side_effect = [
            tool_response,
            final_response
        ]
        
        # Execute
        response = ai_generator_with_mock_client.generate_response(
            query="Test question",
            tools=tool_manager_with_search_tool.get_tool_definitions(),
            tool_manager=tool_manager_with_search_tool
        )
        
        # Verify response handles unknown tool gracefully
        assert response == "I apologize for the confusion..."
        

class TestAIGeneratorToolParameterHandling:
    """Test parameter handling between AI and tools"""
    
    def test_tool_parameter_validation(
        self,
        ai_generator_with_mock_client,
        tool_manager_with_search_tool,
        mock_vector_store
    ):
        """Test that tool parameters are properly validated and passed"""
        # Setup mock response with all possible parameters
        tool_response = create_anthropic_tool_response(
            "search_course_content",
            query="comprehensive query",
            course_name="Advanced Course",
            lesson_number=10
        )
        final_response = create_anthropic_text_response("Parameter test successful")
        
        ai_generator_with_mock_client.client.messages.create.side_effect = [
            tool_response,
            final_response
        ]
        
        # Setup vector store response
        search_results = create_mock_search_results(
            documents=["Advanced content"],
            course_title="Advanced Course",
            lesson_numbers=[10]
        )
        mock_vector_store.search.return_value = search_results
        
        # Execute
        response = ai_generator_with_mock_client.generate_response(
            query="Test parameter passing",
            tools=tool_manager_with_search_tool.get_tool_definitions(),
            tool_manager=tool_manager_with_search_tool
        )
        
        # Verify all parameters were passed correctly
        mock_vector_store.search.assert_called_once_with(
            query="comprehensive query",
            course_name="Advanced Course", 
            lesson_number=10
        )
        
        assert response == "Parameter test successful"
    
    def test_optional_parameter_handling(
        self,
        ai_generator_with_mock_client,
        tool_manager_with_search_tool,
        mock_vector_store
    ):
        """Test handling when AI provides only required parameters"""
        # Setup mock response with only required parameter
        tool_response = create_anthropic_tool_response(
            "search_course_content",
            query="minimal query"
        )
        final_response = create_anthropic_text_response("Minimal parameter test successful")
        
        ai_generator_with_mock_client.client.messages.create.side_effect = [
            tool_response,
            final_response
        ]
        
        # Setup vector store response
        search_results = create_mock_search_results(
            documents=["Basic content"],
            course_title="Any Course"
        )
        mock_vector_store.search.return_value = search_results
        
        # Execute
        response = ai_generator_with_mock_client.generate_response(
            query="Minimal test",
            tools=tool_manager_with_search_tool.get_tool_definitions(),
            tool_manager=tool_manager_with_search_tool
        )
        
        # Verify only required parameters were passed, optional ones are None
        mock_vector_store.search.assert_called_once_with(
            query="minimal query",
            course_name=None,
            lesson_number=None
        )
        
        assert response == "Minimal parameter test successful"


class TestAIGeneratorSystemPromptBehavior:
    """Test AI behavior based on system prompt instructions"""
    
    def test_system_prompt_includes_tool_instructions(self, ai_generator_with_mock_client):
        """Test that system prompt includes proper tool usage instructions"""
        # Setup simple response
        response_mock = create_anthropic_text_response("Test response")
        ai_generator_with_mock_client.client.messages.create.return_value = response_mock
        
        # Execute
        ai_generator_with_mock_client.generate_response(
            query="Test question",
            tools=[{"name": "test_tool"}]
        )
        
        # Verify system prompt content
        call_args = ai_generator_with_mock_client.client.messages.create.call_args
        system_content = call_args[1]['system']
        
        assert "Content Search Tool" in system_content
        assert "Course Outline Tool" in system_content
        assert "Multi-round reasoning" in system_content
        assert "Sequential search strategy" in system_content
    
    def test_system_prompt_with_conversation_history(
        self, 
        ai_generator_with_mock_client
    ):
        """Test system prompt construction with conversation history"""
        # Setup
        history = "User: Previous question\nAI: Previous answer"
        response_mock = create_anthropic_text_response("Test response")
        ai_generator_with_mock_client.client.messages.create.return_value = response_mock
        
        # Execute
        ai_generator_with_mock_client.generate_response(
            query="Follow-up question",
            conversation_history=history,
            tools=[{"name": "test_tool"}]
        )
        
        # Verify conversation history is included
        call_args = ai_generator_with_mock_client.client.messages.create.call_args
        system_content = call_args[1]['system']
        
        assert "Previous conversation:" in system_content
        assert "Previous question" in system_content
        assert "Previous answer" in system_content


class TestAIGeneratorSequentialToolCalling:
    """Test sequential tool calling functionality"""
    
    def test_sequential_tool_calling_two_rounds(
        self,
        ai_generator_with_mock_client,
        tool_manager_with_search_tool,
        mock_vector_store
    ):
        """Test that AI can make tool calls across two separate rounds"""
        # Setup mock responses for 2 rounds
        # Round 1: AI makes first tool call (note: tool expects 'course_title', not 'course_name')
        round1_tool_response = create_anthropic_tool_response(
            "get_course_outline",
            course_title="Course X"
        )
        
        # Round 2: AI makes second tool call based on results
        round2_tool_response = create_anthropic_tool_response(
            "search_course_content", 
            query="neural networks introduction"
        )
        
        # Final response after second tool call
        final_response = create_anthropic_text_response(
            "Based on the comparison, Course Y also covers neural networks in lesson 2."
        )
        
        ai_generator_with_mock_client.client.messages.create.side_effect = [
            round1_tool_response,
            round2_tool_response, 
            final_response
        ]
        
        # Setup tool responses
        from search_tools import CourseOutlineTool
        outline_tool = CourseOutlineTool(mock_vector_store)
        tool_manager_with_search_tool.register_tool(outline_tool)
        
        # Mock vector store methods used by CourseOutlineTool
        mock_vector_store._resolve_course_name.return_value = "Course X"
        mock_vector_store.get_all_courses_metadata.return_value = [{
            'title': 'Course X',
            'course_link': 'http://example.com/courseX',
            'lessons': [
                {'lesson_number': 4, 'lesson_title': 'Neural Networks Introduction'}
            ]
        }]
        
        # Mock search response
        search_results = create_mock_search_results(
            documents=["Course Y also covers neural networks in lesson 2"],
            course_title="Course Y",
            lesson_numbers=[2]
        )
        mock_vector_store.search.return_value = search_results
        
        # Execute
        response = ai_generator_with_mock_client.generate_response_with_sequential_tools(
            query="Search for a course that discusses the same topic as lesson 4 of course X",
            tools=tool_manager_with_search_tool.get_tool_definitions(),
            tool_manager=tool_manager_with_search_tool,
            max_rounds=2
        )
        
        # Verify both tools were executed
        mock_vector_store._resolve_course_name.assert_called_once_with("Course X")
        mock_vector_store.get_all_courses_metadata.assert_called_once()
        mock_vector_store.search.assert_called_once()
        
        # Verify 3 API calls were made (2 tool rounds + 1 final)
        assert ai_generator_with_mock_client.client.messages.create.call_count == 3
        
        assert response == "Based on the comparison, Course Y also covers neural networks in lesson 2."
    
    def test_sequential_tool_calling_terminates_after_one_round(
        self,
        ai_generator_with_mock_client,
        tool_manager_with_search_tool,
        mock_vector_store
    ):
        """Test that sequential calling terminates when AI provides complete answer after one tool use"""
        # Setup mock responses - AI uses tool then gives complete answer
        tool_response = create_anthropic_tool_response(
            "search_course_content",
            query="machine learning basics"
        )
        
        ai_generator_with_mock_client.client.messages.create.side_effect = [
            tool_response,
            # After tool execution, AI gives final answer directly
            create_anthropic_text_response("Machine learning involves training algorithms on data.")
        ]
        
        # Setup search response
        search_results = create_mock_search_results(
            documents=["ML algorithms learn patterns from data"],
            course_title="ML Course"
        )
        mock_vector_store.search.return_value = search_results
        
        # Execute
        response = ai_generator_with_mock_client.generate_response_with_sequential_tools(
            query="What is machine learning?",
            tools=tool_manager_with_search_tool.get_tool_definitions(),
            tool_manager=tool_manager_with_search_tool,
            max_rounds=2
        )
        
        # Verify only 2 API calls (1 tool round + 1 final without tools)
        assert ai_generator_with_mock_client.client.messages.create.call_count == 2
        
        # Verify search was called once
        mock_vector_store.search.assert_called_once_with(
            query="machine learning basics",
            course_name=None,
            lesson_number=None
        )
        
        assert response == "Machine learning involves training algorithms on data."
    
    def test_sequential_tool_calling_no_tools_first_round(
        self,
        ai_generator_with_mock_client,
        tool_manager_with_search_tool
    ):
        """Test that sequential calling handles direct answers without tools"""
        # Setup response without tool use
        direct_response = create_anthropic_text_response(
            "This is general knowledge that doesn't require searching course materials."
        )
        
        ai_generator_with_mock_client.client.messages.create.return_value = direct_response
        
        # Execute
        response = ai_generator_with_mock_client.generate_response_with_sequential_tools(
            query="What is the capital of France?",
            tools=tool_manager_with_search_tool.get_tool_definitions(),
            tool_manager=tool_manager_with_search_tool,
            max_rounds=2
        )
        
        # Verify only one API call was made
        assert ai_generator_with_mock_client.client.messages.create.call_count == 1
        
        assert response == "This is general knowledge that doesn't require searching course materials."
    
    def test_sequential_tool_calling_max_rounds_enforcement(
        self,
        ai_generator_with_mock_client,
        tool_manager_with_search_tool,
        mock_vector_store
    ):
        """Test that sequential calling enforces max rounds limit"""
        # Setup responses for max rounds (2) with tools in both
        round1_response = create_anthropic_tool_response(
            "search_course_content",
            query="first search"
        )
        round2_response = create_anthropic_tool_response(
            "search_course_content", 
            query="second search"
        )
        final_response = create_anthropic_text_response(
            "Final answer after 2 rounds of tool usage."
        )
        
        ai_generator_with_mock_client.client.messages.create.side_effect = [
            round1_response,
            round2_response,
            final_response  # Final call without tools
        ]
        
        # Setup search responses
        search_results = create_mock_search_results(
            documents=["Search result"],
            course_title="Test Course"
        )
        mock_vector_store.search.return_value = search_results
        
        # Execute
        response = ai_generator_with_mock_client.generate_response_with_sequential_tools(
            query="Complex query requiring multiple searches",
            tools=tool_manager_with_search_tool.get_tool_definitions(),
            tool_manager=tool_manager_with_search_tool,
            max_rounds=2
        )
        
        # Verify exactly 3 API calls (2 tool rounds + 1 final without tools)
        assert ai_generator_with_mock_client.client.messages.create.call_count == 3
        
        # Verify 2 searches were made
        assert mock_vector_store.search.call_count == 2
        
        # Verify final call had no tools
        final_call_args = ai_generator_with_mock_client.client.messages.create.call_args_list[2]
        assert "tools" not in final_call_args[1]
        
        assert response == "Final answer after 2 rounds of tool usage."
    
    def test_sequential_tool_calling_with_conversation_history(
        self,
        ai_generator_with_mock_client,
        tool_manager_with_search_tool,
        mock_vector_store
    ):
        """Test sequential calling preserves conversation history"""
        # Setup responses
        tool_response = create_anthropic_tool_response(
            "search_course_content",
            query="advanced neural networks"
        )
        final_response = create_anthropic_text_response(
            "Building on our previous discussion about backpropagation, advanced networks use..."
        )
        
        ai_generator_with_mock_client.client.messages.create.side_effect = [
            tool_response,
            final_response
        ]
        
        # Setup search response
        search_results = create_mock_search_results(
            documents=["Advanced neural networks use complex architectures"],
            course_title="Deep Learning"
        )
        mock_vector_store.search.return_value = search_results
        
        # Execute with history
        conversation_history = "User: What is backpropagation?\nAI: Backpropagation is a learning algorithm..."
        
        response = ai_generator_with_mock_client.generate_response_with_sequential_tools(
            query="Tell me about advanced neural networks",
            conversation_history=conversation_history,
            tools=tool_manager_with_search_tool.get_tool_definitions(),
            tool_manager=tool_manager_with_search_tool,
            max_rounds=2
        )
        
        # Verify conversation history was included in both API calls
        for call_args in ai_generator_with_mock_client.client.messages.create.call_args_list:
            system_content = call_args[1]['system']
            assert "Previous conversation:" in system_content
            assert "What is backpropagation?" in system_content
        
        assert response == "Building on our previous discussion about backpropagation, advanced networks use..."
    
    def test_sequential_tool_calling_handles_tool_errors(
        self,
        ai_generator_with_mock_client,
        tool_manager_with_search_tool,
        mock_vector_store
    ):
        """Test sequential calling handles tool execution errors gracefully"""
        # Setup responses
        tool_response = create_anthropic_tool_response(
            "search_course_content",
            query="test query"
        )
        final_response = create_anthropic_text_response(
            "I encountered an error while searching, but here's what I can tell you..."
        )
        
        ai_generator_with_mock_client.client.messages.create.side_effect = [
            tool_response,
            final_response
        ]
        
        # Setup vector store to raise an exception
        mock_vector_store.search.side_effect = Exception("Database connection error")
        
        # Execute
        response = ai_generator_with_mock_client.generate_response_with_sequential_tools(
            query="Search for something",
            tools=tool_manager_with_search_tool.get_tool_definitions(),
            tool_manager=tool_manager_with_search_tool,
            max_rounds=2
        )
        
        # Verify tool error was handled
        mock_vector_store.search.assert_called_once()
        
        # Verify AI still provided a response
        assert response == "I encountered an error while searching, but here's what I can tell you..."