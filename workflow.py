"""
LangGraph workflow orchestration for document processing
Manages the flow between classification, prompt generation, extraction, and scoring agents
"""

from typing import Dict, Any, Optional
from langgraph.graph import StateGraph, END
from agents import (
    WorkflowState, 
    ClassificationAgent, 
    PromptGenerationAgent,
    ExtractionAgent,
    ScorerAgent
)
from model_clients import ModelClients


class DocumentProcessingWorkflow:
    """
    Orchestrates the multi-agent document processing workflow using LangGraph
    
    Flow:
    1. Classification Agent -> Identify doctype and data elements
    2. Prompt Generation Agent -> Create extraction prompts
    3. Extraction Agent -> Run prompts across multiple models
    4. Scorer Agent -> Evaluate and select best results
    """
    
    def __init__(self):
        """Initialize workflow with agents and build graph"""
        self.model_clients = ModelClients()
        
        # Initialize agents
        self.classification_agent = ClassificationAgent(self.model_clients)
        self.prompt_generation_agent = PromptGenerationAgent(self.model_clients)
        self.extraction_agent = ExtractionAgent(self.model_clients)
        self.scorer_agent = ScorerAgent(self.model_clients)
        
        # Build the workflow graph
        self.graph = self._build_graph()
    
    def _build_graph(self):
        """Build the LangGraph workflow"""
        workflow = StateGraph(WorkflowState)
        
        # Add agent nodes
        workflow.add_node("classify", self._classify_node)
        workflow.add_node("generate_prompts", self._generate_prompts_node)
        workflow.add_node("extract", self._extract_node)
        workflow.add_node("score", self._score_node)
        
        # Define the flow
        workflow.set_entry_point("classify")
        workflow.add_edge("classify", "generate_prompts")
        workflow.add_edge("generate_prompts", "extract")
        workflow.add_edge("extract", "score")
        workflow.add_edge("score", END)
        
        return workflow.compile()
    
    def _classify_node(self, state: WorkflowState) -> Dict[str, Any]:
        """Classification node wrapper"""
        return self.classification_agent(state)
    
    def _generate_prompts_node(self, state: WorkflowState) -> Dict[str, Any]:
        """Prompt generation node wrapper"""
        return self.prompt_generation_agent(state)
    
    def _extract_node(self, state: WorkflowState) -> Dict[str, Any]:
        """Extraction node wrapper"""
        return self.extraction_agent(state)
    
    def _score_node(self, state: WorkflowState) -> Dict[str, Any]:
        """Scoring node wrapper"""
        return self.scorer_agent(state)
    
    def run(self, image_base64: str, ground_truth: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """
        Execute the document processing workflow
        
        Args:
            image_base64: Base64 encoded image of the document
            ground_truth: Optional dictionary of field -> correct value for refinement
        
        Returns:
            Dictionary containing processing results
        """
        # Initialize state
        initial_state: WorkflowState = {
            "image_base64": image_base64,
            "doctype": "",
            "data_elements": [],
            "prompts": {},
            "extraction_results": {},
            "ground_truth": ground_truth or {},
            "refined_prompts": {},
            "final_results": {},
            "messages": []
        }
        
        # Run the workflow
        final_state = self.graph.invoke(initial_state)
        
        # Format and return results
        return {
            "doctype": final_state.get("doctype", "Unknown"),
            "data_elements": final_state.get("data_elements", []),
            "extraction_results": final_state.get("final_results", {}),
            "messages": final_state.get("messages", [])
        }
    
    def stream_run(self, image_base64: str, ground_truth: Optional[Dict[str, str]] = None):
        """
        Stream the workflow execution for real-time updates
        
        Args:
            image_base64: Base64 encoded image of the document
            ground_truth: Optional dictionary of field -> correct value for refinement
        
        Yields:
            State updates as the workflow progresses
        """
        initial_state: WorkflowState = {
            "image_base64": image_base64,
            "doctype": "",
            "data_elements": [],
            "prompts": {},
            "extraction_results": {},
            "ground_truth": ground_truth or {},
            "refined_prompts": {},
            "final_results": {},
            "messages": []
        }
        
        for state in self.graph.stream(initial_state):
            yield state
