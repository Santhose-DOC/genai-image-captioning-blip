## Prototype Development for Image Captioning Using the BLIP Model and Gradio Framework

#### Name : Santhose Arockiaraj J
#### Reg No : 212224230248

### AIM:
To design and deploy a prototype application for image captioning by utilizing the BLIP image-captioning model and integrating it with the Gradio UI framework for user interaction and evaluation.

### PROBLEM STATEMENT:
Develop an interactive image-captioning application that accepts an image as input, processes it using the pretrained BLIP model, and generates a meaningful textual description of the image. The application should provide a simple user interface using Gradio for easy interaction and evaluation.

### DESIGN STEPS:
#### STEP 1: Install and import the required libraries

Install the necessary Python packages such as transformers, torch, Pillow, and gradio. Import the BLIP processor and model from the Transformers library.

#### STEP 2: Load the pretrained BLIP model

Load the pretrained BLIP image-captioning model and its processor. The uploaded image is converted into the required format and passed to the BLIP model for caption generation.

#### STEP 3: Develop and launch the Gradio application

Create a Gradio interface with an image-upload component and a text output component. When the user uploads an image, the BLIP model generates a caption, which is displayed in the output box.

### PROGRAM:
```python
import os
import gradio as gr
from PIL import Image
from google import genai
from google.colab import userdata

# Retrieve the API key from Colab Secrets (Secrets tab -> GEMINI_API_KEY)
api_key = userdata.get("GEMINI_API_KEY")
if not api_key:
    raise ValueError(
        "API Key not found. Add GEMINI_API_KEY in Google Colab Secrets (key icon on the left sidebar)."
    )

client = genai.Client(api_key=api_key)


def captioner(image):
    if image is None:
        return "Please upload an image first."
    try:
        prompt = "Write a short, descriptive caption for this image."
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[image, prompt],
        )
        return response.text
    except Exception as e:
        return f"Error: {str(e)}"


# Only include example files that exist in the current Colab runtime
candidate_examples = ["robo.jpg", "strawberry.jpg", "pups.jpg"]
existing_examples = [path for path in candidate_examples if os.path.exists(path)]

gr.close_all()

demo = gr.Interface(
    fn=captioner,
    inputs=[gr.Image(label="Upload image", type="pil")],
    outputs=[gr.Textbox(label="Caption")],
    title="Image Captioning with Gemini",
    description="Caption any image using the Gemini model",
    flagging_mode="never",
    examples=existing_examples if existing_examples else None,
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT1", 7860))
    demo.launch(share=True, server_port=port)
```

### OUTPUT:

<img width="1919" height="822" alt="image" src="https://github.com/user-attachments/assets/14fd88b6-5541-463e-afe7-f32b2c8b6467" />


### RESULT:
The prototype image-captioning application was successfully developed using the BLIP pretrained model and Gradio framework. The application accepts an image through the Gradio interface and automatically generates a meaningful textual caption. Thus, the proposed system provides a simple and interactive solution for demonstrating AI-based image captioning.
