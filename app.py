import streamlit as st
import ollama
import torch
from diffusers import AutoPipelineForText2Image
from gtts import gTTS
from fpdf import FPDF
import base64
import os
import time

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Story Weaver",
    page_icon="📖",
    layout="wide"
)

# --- Model Loading ---
# This part of the script will run only once, caching the loaded models.
@st.cache_resource
def load_image_generation_model():
    """Loads and caches the text-to-image model."""
    # Use a smaller, faster model for hackathon purposes.
    # For GPU: "stabilityai/sdxl-turbo"
    # For CPU (slower): "SimianLuo/LCM_Dreamshaper_v7"
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo",
        torch_dtype=torch.float16,
        variant="fp16"
    )
    # If you have a GPU, move the model to CUDA.
    if torch.cuda.is_available():
        pipe.to("cuda")
    return pipe

# Load the model and store it in the Streamlit cache.
image_pipe = load_image_generation_model()

# --- Helper Functions ---
def generate_story_outline(prompt, genre, tone, audience):
    """Generates the story outline using the local LLM."""
    system_prompt = f"""
    You are a master storyteller. Create a 4-part story outline (Introduction, Rising Action, Climax, Resolution)
    based on the user's idea. The story must fit the following criteria:
    - Genre: {genre}
    - Tone: {tone}
    - Target Audience: {audience}

    Respond ONLY with the story text for each part, separated by "---". For example:
    Introduction text...
    ---
    Rising Action text...
    ---
    Climax text...
    ---
    Resolution text...
    """
    try:
        response = ollama.chat(
            model='llama3:8b',
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': f"Story Idea: {prompt}"}
            ]
        )
        parts = response['message']['content'].strip().split('---')
        return [p.strip() for p in parts if p.strip()]
    except Exception as e:
        st.error(f"Error communicating with Ollama: {e}")
        return None

def generate_image_prompt(scene_text, art_style):
    """Generates a concise image prompt from scene text using the LLM."""
    system_prompt = f"""
    You are an AI assistant for an image generation model. Your task is to create a short, descriptive,
    and visually rich prompt based on the provided story scene. The prompt should capture the key characters,
    setting, and action.
    - The style should be: {art_style}.
    - Do not exceed 30 words.
    - Respond ONLY with the prompt.
    """
    try:
        response = ollama.chat(
            model='llama3:8b',
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': scene_text}
            ]
        )
        return response['message']['content'].strip()
    except Exception as e:
        st.error(f"Error creating image prompt: {e}")
        return ""

def generate_image(prompt):
    """Generates an image using the loaded Stable Diffusion model."""
    # SDXL-Turbo is fast, so fewer inference steps are needed.
    # For other models, you might need more steps (e.g., 20-30).
    image = image_pipe(prompt=prompt, num_inference_steps=2, guidance_scale=0.0).images[0]
    return image

def create_pdf(story_data):
    """Creates a PDF file from the story text and images."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_font('DejaVu', '', 'DejaVuSans.ttf', uni=True) # Add a font that supports more characters
    pdf.set_font('DejaVu', '', 12)

    for i, scene in enumerate(story_data):
        pdf.add_page()
        pdf.set_font('DejaVu', 'B', 16)
        pdf.cell(0, 10, f"Scene {i+1}", 0, 1, 'C')
        pdf.ln(10)

        pdf.set_font('DejaVu', '', 12)
        pdf.multi_cell(0, 10, scene['text'])
        pdf.ln(10)

        if scene.get('image_path'):
            pdf.image(scene['image_path'], x=None, y=None, w=150)

    # Save PDF to a temporary file
    pdf_output_path = "story.pdf"
    pdf.output(pdf_output_path)
    return pdf_output_path

# --- Streamlit UI ---
st.title("📖 AI Story Weaver")
st.markdown("From a simple idea to a fully illustrated, narrated story. Let's create something magical!")

# Initialize session state to hold the story data
if 'story_scenes' not in st.session_state:
    st.session_state.story_scenes = []

# --- Sidebar for User Inputs ---
with st.sidebar:
    st.header("🎨 Story Configuration")
    story_idea = st.text_area("1. Enter your story idea:", "A lonely robot finds a flower in a post-apocalyptic city.", height=100)
    genre = st.selectbox("2. Select Genre:", ["Fantasy", "Sci-Fi", "Mystery", "Adventure", "Comedy"])
    tone = st.selectbox("3. Select Tone:", ["Epic", "Lighthearted", "Dark", "Whimsical", "Serious"])
    audience = st.selectbox("4. Select Target Audience:", ["Kids", "Teens", "Adults"])
    art_style = st.selectbox("5. Select Art Style:", ["Cartoon", "Anime", "Watercolor", "Photorealistic", "Pixel Art"])

    if st.button("✨ Weave My Story!", use_container_width=True):
        if not story_idea:
            st.warning("Please enter a story idea.")
        else:
            with st.spinner("Dreaming up your narrative..."):
                outline = generate_story_outline(story_idea, genre, tone, audience)
                if outline and len(outline) == 4:
                    st.session_state.story_scenes = [
                        {'title': 'Introduction', 'text': outline[0]},
                        {'title': 'Rising Action', 'text': outline[1]},
                        {'title': 'Climax', 'text': outline[2]},
                        {'title': 'Resolution', 'text': outline[3]},
                    ]
                else:
                    st.error("Failed to generate a valid story outline. Please try again.")

    if st.session_state.story_scenes:
        st.markdown("---")
        st.header("🎵 Audio & Export")
        # Add a placeholder for background music
        st.audio("https://www.chosic.com/wp-content/uploads/2021/04/And-So-It-Begins-Inspired-By-Crusader-Kings-III.mp3", format="audio/mp3", start_time=0)
        st.caption("Background Music")

        if st.button("📚 Export to PDF", use_container_width=True):
            # Ensure images are generated and saved before creating PDF
            all_images_generated = all('image_path' in scene for scene in st.session_state.story_scenes)
            if not all_images_generated:
                st.warning("Please generate all images before exporting to PDF.")
            else:
                with st.spinner("Creating your storybook..."):
                    pdf_path = create_pdf(st.session_state.story_scenes)
                    with open(pdf_path, "rb") as f:
                        st.download_button(
                            label="Download PDF",
                            data=f,
                            file_name="My_AI_Story.pdf",
                            mime="application/pdf"
                        )
                    os.remove(pdf_path) # Clean up temporary file


# --- Main Content Area for Story Display ---
if st.session_state.story_scenes:
    for i, scene in enumerate(st.session_state.story_scenes):
        st.markdown(f"## {i+1}. {scene['title']}")

        # Display and edit story text
        scene['text'] = st.text_area(f"Scene {i+1} Text:", value=scene['text'], height=150, key=f"text_{i}")

        # Image Prompt Generation and Editing
        if f"img_prompt_{i}" not in scene:
            with st.spinner(f"Generating image concept for Scene {i+1}..."):
                scene[f"img_prompt_{i}"] = generate_image_prompt(scene['text'], art_style)

        scene[f"img_prompt_{i}"] = st.text_input(f"Image Prompt for Scene {i+1}:", value=scene[f"img_prompt_{i}"], key=f"prompt_edit_{i}")

        col1, col2 = st.columns([1, 3])
        with col1:
            if st.button(f"🖼️ Generate Image {i+1}", key=f"gen_img_{i}"):
                with st.spinner(f"Painting Scene {i+1}..."):
                    generated_image = generate_image(scene[f"img_prompt_{i}"])
                    scene['image'] = generated_image
                    # Save image to a temporary file for PDF export
                    img_path = f"temp_scene_{i}.png"
                    generated_image.save(img_path)
                    scene['image_path'] = img_path

        # Display the generated image
        if 'image' in scene:
            st.image(scene['image'], caption=f"Illustration for Scene {i+1}", use_column_width=True)

        # Text-to-Speech Narration
        if st.button(f"🔊 Narrate Scene {i+1}", key=f"tts_{i}"):
            with st.spinner("Recording narration..."):
                try:
                    tts = gTTS(scene['text'], lang='en')
                    tts_file = f"narration_{i}.mp3"
                    tts.save(tts_file)
                    st.audio(tts_file)
                    # os.remove(tts_file) # Optional: clean up audio file
                except Exception as e:
                    st.error(f"Could not generate audio: {e}")

        st.markdown("---")

else:
    st.info("Configure your story in the sidebar and click 'Weave My Story!' to begin.")