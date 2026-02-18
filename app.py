import streamlit as st
import rag_engine as rag
import time
import os

# -----------------------------------------------------------------------------
# 1. Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# 2. Custom CSS & Styling (Light Theme)
# -----------------------------------------------------------------------------
st.markdown("""
<style>
    /* Global Settings */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
        color: #1a1a1a;
    }
    
    .stApp {
        background-color: #f8f9fa; /* Light background */
    }
    
    /* Header Gradient */
    .gradient-text {
        background: linear-gradient(120deg, #2563eb, #9333ea);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3em;
        padding-bottom: 10px;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e5e7eb;
        box-shadow: 2px 0 10px rgba(0,0,0,0.05);
    }
    
    /* Button Styling - Clean Blue */
    .stButton button {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        color: white !important;
        border: none;
        padding: 12px 24px;
        font-size: 16px;
        border-radius: 12px;
        font-weight: 600;
        box-shadow: 0 4px 6px rgba(37, 99, 235, 0.2);
        transition: all 0.2s ease;
    }
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(37, 99, 235, 0.3);
    }

    /* Chat Bubbles */
    .stChatMessage {
        background-color: #ffffff;
        border-radius: 16px;
        padding: 1rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        border: 1px solid #f0f0f0;
    }
    .stChatMessage[data-testid="stChatMessageUser"] {
        background-color: #eff6ff; /* Light Blue */
        border-left: 5px solid #2563eb;
    }
    .stChatMessage[data-testid="stChatMessageAssistant"] {
        background-color: #ffffff;
        border-left: 5px solid #9333ea; /* Purple accent */
    }
    
    /* Input Field */
    .stTextInput input {
        background-color: #ffffff;
        color: #1a1a1a;
        border-radius: 12px;
        border: 2px solid #e5e7eb;
        padding: 12px;
    }
    .stTextInput input:focus {
        border-color: #2563eb;
    }
    
    /* Sources Expander */
    .streamlit-expanderHeader {
        background-color: #f3f4f6;
        color: #374151;
        border-radius: 8px;
        font-weight: 600;
    }
    
    /* Status Container */
    [data-testid="stStatusWidget"] {
        border-radius: 12px;
        border: 1px solid #e5e7eb;
        background-color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 3. Session State Initialization
# -----------------------------------------------------------------------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -----------------------------------------------------------------------------
# 4. Sidebar UI
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<h2 style='text-align: center; color: #1e3a8a;'>📄 AI Doc Assistant</h2>", unsafe_allow_html=True)
    st.caption("AI Document Analysis System")
    st.markdown("---")
    
    st.markdown("### 📂 Document Input")
    uploaded_file = st.file_uploader("Upload PDF File", type=["pdf"], label_visibility="collapsed")
    
    if uploaded_file:
        st.success(f"📎 {uploaded_file.name}")
        if st.button("🚀 Process Document", use_container_width=True):
            with st.status("Initializing Systems...", expanded=True) as status:
                st.write("📄 Reading PDF...")
                documents = rag.load_document(uploaded_file)
                
                st.write(f"✂️ Splitting into {len(documents)} segments...")
                chunks = rag.split_text(documents)
                
                st.write("🧠 Generating embeddings...")
                st.session_state.vector_store = rag.create_vector_store(chunks)
                st.session_state.qa_chain = rag.get_qa_chain(st.session_state.vector_store)
                
                status.update(label="✅ Ready for Questions!", state="complete", expanded=False)
    
    st.markdown("---")
    st.markdown("### ⚙️ Actions")
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()
        
    st.markdown("---")
    with st.expander("ℹ️ System Status"):
        st.write("**LLM:** Groq Llama 3.1 8B")
        st.write("**Mode:** Cloud Inference")
        st.write("**Data:** Local Vector Store")

# -----------------------------------------------------------------------------
# 5. Main Content UI
# -----------------------------------------------------------------------------
st.markdown('<div class="gradient-text">Knowledge Engine</div>', unsafe_allow_html=True)
st.markdown("##### 🔍 Upload a PDF to the sidebar to begin analysis.")

# Display Chat History
if st.session_state.qa_chain:
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat Input
    if prompt := st.chat_input("Ask a question about the document..."):
        # 1. User Message
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # 2. Assistant Response
        with st.chat_message("assistant"):
            start_time = time.time()
            
            with st.spinner("⚡ Thinking..."):
                response = st.session_state.qa_chain.invoke({"query": prompt})
                
            end_time = time.time()
            execution_time = end_time - start_time
            
            answer = response["result"]
            sources = response["source_documents"]
            
            # Display Answer
            st.markdown(answer)
            
            # Display Sources (Expandable)
            source_label = f"📚 View Citations ({execution_time:.3f}s)"
            with st.expander(source_label, expanded=False):
                st.info(f"Response generated in {execution_time:.4f} seconds using Groq LPU.")
                for i, doc in enumerate(sources):
                    page = doc.metadata.get('page', 'Unknown')
                    st.markdown(f"**Reference {i+1} (Page {page})**")
                    st.caption(doc.page_content[:350] + "...")
                    st.divider()

            # Save to history
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

else:
    # Empty State - Light/Clean
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns([1, 1])
    with col1:
        st.info("👈 **Start Here:** Upload your PDF in the sidebar.")
    with col2:
        st.success("✨ **Tip:** Questions are answered instantly via Groq.")
