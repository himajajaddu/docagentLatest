import streamlit as st
import base64
import io
from PIL import Image
from typing import Dict, List, Any, Optional
import json

from workflow import DocumentProcessingWorkflow
from model_clients import setup_model_clients

st.set_page_config(
    page_title="Document Processing Agent",
    layout="wide",
    initial_sidebar_state="expanded"
)

def initialize_session_state():
    """Initialize all session state variables"""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'workflow_state' not in st.session_state:
        st.session_state.workflow_state = None
    if 'processing_status' not in st.session_state:
        st.session_state.processing_status = []
    if 'results' not in st.session_state:
        st.session_state.results = None
    if 'show_ground_truth_form' not in st.session_state:
        st.session_state.show_ground_truth_form = False
    if 'ground_truth_data' not in st.session_state:
        st.session_state.ground_truth_data = {}
    if 'uploaded_document' not in st.session_state:
        st.session_state.uploaded_document = None
    if 'workflow' not in st.session_state:
        try:
            st.session_state.workflow = DocumentProcessingWorkflow()
        except Exception as e:
            st.session_state.workflow = None
            st.session_state.workflow_error = str(e)

def encode_image_to_base64(image_bytes):
    """Convert image bytes to base64 string"""
    return base64.b64encode(image_bytes).decode('utf-8')

def render_progress_bar(status_list: List[Dict[str, Any]]):
    """Render progress status bar showing workflow stages"""
    stages = [
        {"name": "Classification", "key": "classification"},
        {"name": "Prompt Generation", "key": "prompt_generation"},
        {"name": "Extraction", "key": "extraction"},
        {"name": "Scoring", "key": "scoring"},
        {"name": "Results", "key": "results"}
    ]
    
    st.markdown("### Processing Status")
    
    cols = st.columns(len(stages))
    for idx, stage in enumerate(stages):
        with cols[idx]:
            status = "pending"
            for status_item in status_list:
                if status_item.get("stage") == stage["key"]:
                    status = status_item.get("status", "pending")
                    break
            
            if status == "completed":
                st.markdown(f"✅ **{stage['name']}**")
            elif status == "in_progress":
                st.markdown(f"⏳ **{stage['name']}**")
            else:
                st.markdown(f"⚪ {stage['name']}")
    
    st.markdown("---")

def render_chatbot():
    """Render chatbot interface on the left panel"""
    st.header("📄 Document Processing Chat")
    
    uploaded_file = st.file_uploader(
        "Upload a document (PDF, PNG, JPG)",
        type=['pdf', 'png', 'jpg', 'jpeg'],
        help="Upload a document to process"
    )
    
    if uploaded_file is not None and uploaded_file != st.session_state.uploaded_document:
        st.session_state.uploaded_document = uploaded_file
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"Document '{uploaded_file.name}' uploaded successfully! Click 'Process Document' to begin analysis."
        })
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    if st.session_state.uploaded_document:
        col1, col2 = st.columns([1, 1])
        with col1:
            if st.button("🚀 Process Document", use_container_width=True):
                process_document()
        with col2:
            if st.button("🔄 Clear", use_container_width=True):
                st.session_state.messages = []
                st.session_state.uploaded_document = None
                st.session_state.results = None
                st.session_state.processing_status = []
                st.session_state.show_ground_truth_form = False
                st.rerun()
    
    user_input = st.chat_input("Ask a question about the document...")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.session_state.messages.append({
            "role": "assistant",
            "content": "I'm focused on document processing. Please upload a document and click 'Process Document' to begin."
        })
        st.rerun()

def process_document():
    """Process the uploaded document through the agent workflow"""
    if not st.session_state.uploaded_document:
        st.error("Please upload a document first")
        return
    
    if st.session_state.workflow is None:
        st.error(f"Workflow initialization failed: {st.session_state.get('workflow_error', 'Unknown error')}")
        st.info("Please ensure you have set up the required API keys (OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY)")
        return
    
    st.session_state.messages.append({
        "role": "assistant",
        "content": "🔄 Processing document through multi-agent workflow..."
    })
    
    try:
        file_bytes = st.session_state.uploaded_document.read()
        file_name = st.session_state.uploaded_document.name
        
        image_base64 = None
        if file_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_base64 = encode_image_to_base64(file_bytes)
        elif file_name.lower().endswith('.pdf'):
            from pdf2image import convert_from_bytes
            images = convert_from_bytes(file_bytes, first_page=1, last_page=1)
            if images:
                img_byte_arr = io.BytesIO()
                images[0].save(img_byte_arr, format='PNG')
                image_base64 = encode_image_to_base64(img_byte_arr.getvalue())
        
        if not image_base64:
            st.error("Could not process document. Please upload a valid image or PDF.")
            return
        
        progress_container = st.empty()
        
        def update_status(stage: str, status: str):
            found = False
            for item in st.session_state.processing_status:
                if item['stage'] == stage:
                    item['status'] = status
                    found = True
                    break
            if not found:
                st.session_state.processing_status.append({'stage': stage, 'status': status})
            
            with progress_container.container():
                st.markdown("### Processing Status")
                stages = [
                    {"name": "Classification", "key": "classification"},
                    {"name": "Prompt Generation", "key": "prompt_generation"},
                    {"name": "Extraction", "key": "extraction"},
                    {"name": "Scoring", "key": "scoring"},
                    {"name": "Results", "key": "results"}
                ]
                
                cols = st.columns(len(stages))
                for idx, stage_info in enumerate(stages):
                    with cols[idx]:
                        stage_status = "pending"
                        for status_item in st.session_state.processing_status:
                            if status_item.get("stage") == stage_info["key"]:
                                stage_status = status_item.get("status", "pending")
                                break
                        
                        if stage_status == "completed":
                            st.markdown(f"✅ **{stage_info['name']}**")
                        elif stage_status == "in_progress":
                            st.markdown(f"⏳ **{stage_info['name']}**")
                        else:
                            st.markdown(f"⚪ {stage_info['name']}")
        
        update_status("classification", "in_progress")
        
        result = st.session_state.workflow.run(
            image_base64=image_base64,
            ground_truth=st.session_state.ground_truth_data if st.session_state.ground_truth_data else None
        )
        
        st.session_state.results = result
        
        update_status("classification", "completed")
        update_status("prompt_generation", "completed")
        update_status("extraction", "completed")
        update_status("scoring", "completed")
        update_status("results", "completed")
        
        st.session_state.messages.append({
            "role": "assistant",
            "content": "✅ Document processing complete! Check the results panel on the right."
        })
        
        st.rerun()
        
    except Exception as e:
        st.error(f"Error processing document: {str(e)}")
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"❌ Error: {str(e)}"
        })
        st.rerun()

def render_results_panel():
    """Render results and ground truth form on the right panel"""
    st.header("📊 Processing Results")
    
    # Always show the progress bar to display workflow stages
    render_progress_bar(st.session_state.processing_status)
    
    if st.session_state.results:
        results = st.session_state.results
        
        st.subheader("Document Classification")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Document Type", results.get('doctype', 'Unknown'))
        with col2:
            st.metric("Data Elements Found", len(results.get('data_elements', [])))
        
        st.markdown("---")
        st.subheader("Extracted Data & Model Selection")
        
        if 'extraction_results' in results:
            for element in results.get('data_elements', []):
                with st.expander(f"📝 {element}", expanded=True):
                    element_results = results['extraction_results'].get(element, {})
                    
                    best_model = element_results.get('best_model', 'N/A')
                    best_value = element_results.get('best_value', 'N/A')
                    confidence = element_results.get('confidence', 0)
                    
                    st.markdown(f"**Best Model:** {best_model}")
                    st.markdown(f"**Extracted Value:** `{best_value}`")
                    st.progress(confidence / 100 if confidence <= 100 else confidence)
                    st.caption(f"Confidence: {confidence:.1f}%")
                    
                    st.markdown("**All Model Results:**")
                    model_results = element_results.get('all_results', {})
                    for model_name, value in model_results.items():
                        st.text(f"  • {model_name}: {value}")
                    
                    st.markdown(f"**Prompt Used:** {element_results.get('prompt', 'N/A')}")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Results Look Good", use_container_width=True):
                st.success("Great! Your document has been processed successfully.")
                st.balloons()
        
        with col2:
            if st.button("📝 Provide Ground Truth", use_container_width=True):
                st.session_state.show_ground_truth_form = True
                st.rerun()
        
        if st.session_state.show_ground_truth_form:
            render_ground_truth_form(results)
    
    else:
        st.info("👈 Upload a document and click 'Process Document' to see results here.")

def render_ground_truth_form(results: Dict[str, Any]):
    """Render form to collect ground truth for prompt refinement"""
    st.markdown("---")
    st.subheader("🎯 Ground Truth Input")
    st.markdown("Provide the correct values to improve extraction accuracy.")
    
    with st.form("ground_truth_form"):
        ground_truth = {}
        
        for element in results.get('data_elements', []):
            element_results = results['extraction_results'].get(element, {})
            current_value = element_results.get('best_value', '')
            
            st.markdown(f"**{element}**")
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.text_input(
                    "Extracted Value",
                    value=current_value,
                    disabled=True,
                    key=f"extracted_{element}"
                )
            
            with col2:
                ground_truth[element] = st.text_input(
                    "Ground Truth",
                    value="",
                    key=f"ground_truth_{element}",
                    placeholder="Enter correct value"
                )
        
        submitted = st.form_submit_button("🔄 Refine Prompts & Re-process", use_container_width=True)
        
        if submitted:
            st.session_state.ground_truth_data = {k: v for k, v in ground_truth.items() if v}
            st.session_state.show_ground_truth_form = False
            
            if st.session_state.ground_truth_data:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Ground truth received for {len(st.session_state.ground_truth_data)} fields. Re-processing document..."
                })
                st.session_state.processing_status = []
                process_document()
            else:
                st.warning("Please provide at least one ground truth value.")

def main():
    """Main application"""
    initialize_session_state()
    
    st.title("🤖 AI Document Processing Agent")
    st.markdown("Multi-agent system for intelligent document classification and data extraction")
    
    if st.session_state.workflow is None and 'workflow_error' in st.session_state:
        st.warning("⚠️ API keys are required for this application to work.")
        st.info("Please set up your API keys using the Secrets panel in Replit.")
    
    left_col, right_col = st.columns([1, 1.5])
    
    with left_col:
        render_chatbot()
    
    with right_col:
        render_results_panel()

if __name__ == "__main__":
    main()
