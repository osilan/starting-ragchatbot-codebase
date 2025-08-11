"""
API endpoint tests for the RAG system FastAPI application.

These tests cover the main API endpoints:
- POST /api/query: Query processing with RAG system
- GET /api/courses: Course statistics retrieval  
- GET /: Root endpoint

Uses TestClient and mocked dependencies to avoid external API calls
and database dependencies during testing.
"""

import pytest
from fastapi import status
from unittest.mock import Mock


@pytest.mark.api
class TestQueryEndpoint:
    """Test the /api/query POST endpoint"""
    
    def test_query_with_session_id(self, test_client, sample_query_request, expected_query_response):
        """Test querying with an existing session ID"""
        response = test_client.post("/api/query", json=sample_query_request)
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        
        assert "answer" in data
        assert "sources" in data
        assert "session_id" in data
        assert data["session_id"] == sample_query_request["session_id"]
        assert len(data["sources"]) > 0
        assert data["sources"][0]["title"] == "Test Course"
        assert data["sources"][0]["link"] == "https://example.com"
    
    def test_query_without_session_id(self, test_client, sample_query_request_no_session):
        """Test querying without session ID - should create new session"""
        response = test_client.post("/api/query", json=sample_query_request_no_session)
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        
        assert "answer" in data
        assert "sources" in data
        assert "session_id" in data
        assert data["session_id"] == "test-session-123"  # From mock
    
    def test_query_invalid_request_body(self, test_client):
        """Test query with invalid request body"""
        invalid_request = {"invalid_field": "test"}
        
        response = test_client.post("/api/query", json=invalid_request)
        
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    
    def test_query_empty_query(self, test_client):
        """Test query with empty query string"""
        empty_query = {"query": ""}
        
        response = test_client.post("/api/query", json=empty_query)
        
        assert response.status_code == status.HTTP_200_OK
        # Should still process empty query, mock will return standard response
    
    def test_query_rag_system_error(self, test_client, test_app):
        """Test handling of RAG system errors"""
        # Configure mock to raise exception
        test_app.state.mock_rag.query.side_effect = Exception("Database connection error")
        
        request = {"query": "test query"}
        response = test_client.post("/api/query", json=request)
        
        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        
        # Reset mock for other tests
        test_app.state.mock_rag.query.side_effect = None
        test_app.state.mock_rag.query.return_value = (
            "Test response from AI", 
            [{"title": "Test Course", "link": "https://example.com"}]
        )
    
    def test_query_with_string_sources(self, test_client, test_app):
        """Test query response when sources are plain strings"""
        # Configure mock to return string sources
        test_app.state.mock_rag.query.return_value = (
            "Test response",
            ["Plain string source 1", "Plain string source 2"]
        )
        
        request = {"query": "test query"}
        response = test_client.post("/api/query", json=request)
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        
        assert len(data["sources"]) == 2
        assert data["sources"][0]["title"] == "Plain string source 1"
        assert data["sources"][0]["link"] is None
        assert data["sources"][1]["title"] == "Plain string source 2"
        assert data["sources"][1]["link"] is None


@pytest.mark.api
class TestCoursesEndpoint:
    """Test the /api/courses GET endpoint"""
    
    def test_get_course_stats(self, test_client, expected_course_stats):
        """Test retrieving course statistics"""
        response = test_client.get("/api/courses")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        
        assert "total_courses" in data
        assert "course_titles" in data
        assert data["total_courses"] == expected_course_stats["total_courses"]
        assert data["course_titles"] == expected_course_stats["course_titles"]
    
    def test_get_course_stats_empty(self, test_client, test_app):
        """Test course stats when no courses exist"""
        # Configure mock to return empty analytics
        test_app.state.mock_rag.get_course_analytics.return_value = {
            "total_courses": 0,
            "course_titles": []
        }
        
        response = test_client.get("/api/courses")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        
        assert data["total_courses"] == 0
        assert data["course_titles"] == []
    
    def test_get_course_stats_error(self, test_client, test_app):
        """Test handling of analytics errors"""
        # Configure mock to raise exception
        test_app.state.mock_rag.get_course_analytics.side_effect = Exception("Analytics error")
        
        response = test_client.get("/api/courses")
        
        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR


@pytest.mark.api
class TestRootEndpoint:
    """Test the root / GET endpoint"""
    
    def test_root_endpoint(self, test_client):
        """Test root endpoint returns basic info"""
        response = test_client.get("/")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        
        assert "message" in data
        assert data["message"] == "RAG System API"


@pytest.mark.api
class TestAPIValidation:
    """Test API request/response validation"""
    
    def test_query_request_validation(self, test_client):
        """Test various query request validation scenarios"""
        # Missing query field
        response = test_client.post("/api/query", json={})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        
        # Wrong data type for query
        response = test_client.post("/api/query", json={"query": 123})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        
        # Wrong data type for session_id
        response = test_client.post("/api/query", json={"query": "test", "session_id": 123})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    
    def test_content_type_validation(self, test_client):
        """Test API handles different content types appropriately"""
        # Valid JSON
        response = test_client.post(
            "/api/query", 
            json={"query": "test"},
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == status.HTTP_200_OK
        
        # Invalid content type
        response = test_client.post(
            "/api/query",
            data="query=test",
            headers={"Content-Type": "application/x-www-form-urlencoded"}
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


@pytest.mark.api
class TestAPIIntegration:
    """Integration tests for API workflow"""
    
    def test_complete_query_workflow(self, test_client):
        """Test complete query workflow from request to response"""
        # Step 1: Query without session (creates new session)
        request1 = {"query": "What is machine learning?"}
        response1 = test_client.post("/api/query", json=request1)
        
        assert response1.status_code == status.HTTP_200_OK
        data1 = response1.json()
        session_id = data1["session_id"]
        
        # Step 2: Query with existing session
        request2 = {"query": "Tell me more", "session_id": session_id}
        response2 = test_client.post("/api/query", json=request2)
        
        assert response2.status_code == status.HTTP_200_OK
        data2 = response2.json()
        assert data2["session_id"] == session_id
        
        # Step 3: Get course statistics
        response3 = test_client.get("/api/courses")
        
        assert response3.status_code == status.HTTP_200_OK
        assert "total_courses" in response3.json()
    
    def test_concurrent_requests(self, test_client):
        """Test API can handle multiple concurrent requests"""
        import concurrent.futures
        import threading
        
        def make_request(query_text):
            return test_client.post("/api/query", json={"query": query_text})
        
        queries = [f"Query {i}" for i in range(5)]
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(make_request, query) for query in queries]
            responses = [future.result() for future in concurrent.futures.as_completed(futures)]
        
        # All requests should succeed
        for response in responses:
            assert response.status_code == status.HTTP_200_OK
            assert "answer" in response.json()
            assert "sources" in response.json()
            assert "session_id" in response.json()


@pytest.mark.api 
@pytest.mark.slow
class TestAPIPerformance:
    """Performance tests for API endpoints"""
    
    def test_query_response_time(self, test_client):
        """Test query endpoint response time is reasonable"""
        import time
        
        request = {"query": "Test performance query"}
        
        start_time = time.time()
        response = test_client.post("/api/query", json=request)
        end_time = time.time()
        
        assert response.status_code == status.HTTP_200_OK
        assert (end_time - start_time) < 1.0  # Should respond within 1 second for mocked test
    
    def test_large_query_handling(self, test_client):
        """Test API can handle large query strings"""
        large_query = "A" * 10000  # 10KB query string
        
        request = {"query": large_query}
        response = test_client.post("/api/query", json=request)
        
        assert response.status_code == status.HTTP_200_OK
        assert "answer" in response.json()