"""
LangGraph-based agents for document processing workflow
Each agent has a specific role in the document processing pipeline
"""

import json
from typing import Dict, Any, List, TypedDict, Annotated
import operator
from model_clients import ModelClients


class WorkflowState(TypedDict):
    """State object passed between agents in the workflow"""
    image_base64: str
    doctype: str
    data_elements: List[str]
    prompts: Dict[str, str]
    extraction_results: Dict[str, Dict[str, Any]]
    ground_truth: Dict[str, str]
    refined_prompts: Dict[str, str]
    final_results: Dict[str, Any]
    messages: Annotated[List[str], operator.add]


class ClassificationAgent:
    """Agent responsible for classifying documents and identifying data elements"""
    
    def __init__(self, model_clients: ModelClients):
        self.model_clients = model_clients
    
    def __call__(self, state: WorkflowState) -> Dict[str, Any]:
        """Classify document and extract data elements"""
        image_base64 = state.get("image_base64", "")
        
        classification_prompt = """Analyze this document image and provide:
1. Document Type (e.g., Invoice, Receipt, ID Card, Bank Statement, etc.)
2. List of data elements/fields that should be extracted from this document type

Respond in JSON format:
{
    "doctype": "document type here",
    "data_elements": ["element1", "element2", "element3", ...]
}

Be specific with data element names (e.g., "Invoice Number", "Total Amount", "Date", "Vendor Name", etc.)
"""
        
        try:
            response = self.model_clients.call_openai_vision(
                classification_prompt, 
                image_base64
            )
            
            # Try to parse JSON response
            if response.startswith("Error:"):
                return {
                    "doctype": "Unknown",
                    "data_elements": [],
                    "messages": [f"Classification failed: {response}"]
                }
            
            # Extract JSON from response
            response_clean = response.strip()
            if "```json" in response_clean:
                response_clean = response_clean.split("```json")[1].split("```")[0].strip()
            elif "```" in response_clean:
                response_clean = response_clean.split("```")[1].split("```")[0].strip()
            
            result = json.loads(response_clean)
            
            return {
                "doctype": result.get("doctype", "Unknown"),
                "data_elements": result.get("data_elements", []),
                "messages": [f"Document classified as: {result.get('doctype', 'Unknown')}"]
            }
            
        except json.JSONDecodeError as e:
            # Fallback: try to extract information from text
            return {
                "doctype": "Document",
                "data_elements": ["Text Content", "Date", "Amount"],
                "messages": [f"Classification partial success with fallback"]
            }
        except Exception as e:
            return {
                "doctype": "Unknown",
                "data_elements": [],
                "messages": [f"Classification error: {str(e)}"]
            }


class PromptGenerationAgent:
    """Agent responsible for generating extraction prompts for each data element"""
    
    def __init__(self, model_clients: ModelClients):
        self.model_clients = model_clients
    
    def __call__(self, state: WorkflowState) -> Dict[str, Any]:
        """Generate optimized prompts for extracting each data element"""
        doctype = state.get("doctype", "Document")
        data_elements = state.get("data_elements", [])
        ground_truth = state.get("ground_truth", {})
        
        prompts = {}
        
        for element in data_elements:
            # Check if we have ground truth for this element to refine the prompt
            if element in ground_truth:
                prompt_generation_request = f"""Create an optimized extraction prompt for the field "{element}" from a {doctype}.

The previous prompt did not extract the correct value. The correct value should be: "{ground_truth[element]}"

Generate a precise, clear prompt that will help extract this exact field value from the document image.
The prompt should be specific about:
- What to look for
- Format expected
- Any specific location hints

Respond with just the extraction prompt, no explanations."""
            else:
                prompt_generation_request = f"""Create an optimized extraction prompt for the field "{element}" from a {doctype}.

Generate a precise, clear prompt that will help extract this field value from the document image.
The prompt should be specific about:
- What to look for
- Format expected
- Common locations in {doctype} documents

Respond with just the extraction prompt, no explanations."""
            
            try:
                generated_prompt = self.model_clients.call_openai_text(
                    prompt_generation_request
                )
                
                if not generated_prompt.startswith("Error:"):
                    prompts[element] = generated_prompt.strip()
                else:
                    # Fallback simple prompt
                    prompts[element] = f"Extract the {element} from this {doctype}. Provide only the value, no explanation."
                    
            except Exception as e:
                # Fallback simple prompt
                prompts[element] = f"Extract the {element} from this {doctype}. Provide only the value, no explanation."
        
        return {
            "prompts": prompts,
            "messages": [f"Generated {len(prompts)} extraction prompts"]
        }


class ExtractionAgent:
    """Agent responsible for running extraction prompts across multiple models"""
    
    def __init__(self, model_clients: ModelClients):
        self.model_clients = model_clients
    
    def __call__(self, state: WorkflowState) -> Dict[str, Any]:
        """Extract data using all available models for each data element"""
        image_base64 = state.get("image_base64", "")
        prompts = state.get("prompts", {})
        
        extraction_results = {}
        
        for element, prompt in prompts.items():
            # Run extraction with all models in parallel
            model_results = self.model_clients.extract_with_all_models(
                prompt, 
                image_base64
            )
            
            extraction_results[element] = {
                "prompt": prompt,
                "all_results": model_results,
                "best_model": None,
                "best_value": None,
                "confidence": 0
            }
        
        return {
            "extraction_results": extraction_results,
            "messages": [f"Extracted data for {len(extraction_results)} elements using multiple models"]
        }


class ScorerAgent:
    """Agent responsible for evaluating extractions and selecting best model"""
    
    def __init__(self, model_clients: ModelClients):
        self.model_clients = model_clients
    
    def __call__(self, state: WorkflowState) -> Dict[str, Any]:
        """Score and compare model outputs to select the best extraction"""
        image_base64 = state.get("image_base64", "")
        extraction_results = state.get("extraction_results", {})
        ground_truth = state.get("ground_truth", {})
        
        final_results = {}
        
        for element, results in extraction_results.items():
            all_results = results.get("all_results", {})
            prompt = results.get("prompt", "")
            
            # If ground truth is provided, use it for evaluation
            if element in ground_truth:
                correct_value = ground_truth[element]
                best_model = None
                best_match_score = 0
                
                for model_name, extracted_value in all_results.items():
                    # Simple similarity check
                    if extracted_value and not extracted_value.startswith("Error:"):
                        similarity = self._calculate_similarity(
                            extracted_value, 
                            correct_value
                        )
                        if similarity > best_match_score:
                            best_match_score = similarity
                            best_model = model_name
                
                if best_model:
                    final_results[element] = {
                        "prompt": prompt,
                        "all_results": all_results,
                        "best_model": best_model,
                        "best_value": all_results[best_model],
                        "confidence": best_match_score
                    }
                else:
                    # Fallback to first non-error result
                    for model_name, value in all_results.items():
                        if not value.startswith("Error:"):
                            final_results[element] = {
                                "prompt": prompt,
                                "all_results": all_results,
                                "best_model": model_name,
                                "best_value": value,
                                "confidence": 50.0
                            }
                            break
            else:
                # No ground truth: Use AI to score results
                scoring_prompt = f"""You are evaluating extraction results for the field "{element}".

Here are the results from different models:
{json.dumps(all_results, indent=2)}

Analyze which result is most likely correct by considering:
1. Consistency with the field type
2. Formatting and structure
3. Reasonable values for this field type

Respond in JSON format:
{{
    "best_model": "model name",
    "confidence": confidence score (0-100),
    "reasoning": "brief explanation"
}}
"""
                
                try:
                    evaluation = self.model_clients.call_openai_text(
                        scoring_prompt,
                        response_format="json"
                    )
                    
                    # Parse evaluation
                    eval_clean = evaluation.strip()
                    if "```json" in eval_clean:
                        eval_clean = eval_clean.split("```json")[1].split("```")[0].strip()
                    elif "```" in eval_clean:
                        eval_clean = eval_clean.split("```")[1].split("```")[0].strip()
                    
                    eval_result = json.loads(eval_clean)
                    best_model = eval_result.get("best_model")
                    confidence = eval_result.get("confidence", 75)
                    
                    if best_model and best_model in all_results:
                        final_results[element] = {
                            "prompt": prompt,
                            "all_results": all_results,
                            "best_model": best_model,
                            "best_value": all_results[best_model],
                            "confidence": confidence
                        }
                    else:
                        # Fallback: pick first non-error result
                        for model_name, value in all_results.items():
                            if value and not value.startswith("Error:"):
                                final_results[element] = {
                                    "prompt": prompt,
                                    "all_results": all_results,
                                    "best_model": model_name,
                                    "best_value": value,
                                    "confidence": 70.0
                                }
                                break
                                
                except Exception as e:
                    # Fallback: pick first non-error result
                    for model_name, value in all_results.items():
                        if value and not value.startswith("Error:"):
                            final_results[element] = {
                                "prompt": prompt,
                                "all_results": all_results,
                                "best_model": model_name,
                                "best_value": value,
                                "confidence": 60.0
                            }
                            break
        
        return {
            "extraction_results": final_results,
            "final_results": final_results,
            "messages": [f"Scored and selected best models for {len(final_results)} elements"]
        }
    
    def _calculate_similarity(self, str1: str, str2: str) -> float:
        """Simple string similarity calculation"""
        if not str1 or not str2:
            return 0.0
        
        str1 = str1.lower().strip()
        str2 = str2.lower().strip()
        
        if str1 == str2:
            return 100.0
        
        if str2 in str1 or str1 in str2:
            return 85.0
        
        # Simple character overlap
        common = set(str1) & set(str2)
        total = set(str1) | set(str2)
        
        if total:
            return (len(common) / len(total)) * 100
        
        return 0.0
