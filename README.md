🌍 English-French Machine Translation with Attention Visualizer

An interactive Neural Machine Translation project that translates English sentences into French using an LSTM Encoder-Decoder architecture with Bahdanau Attention.

The project also visualizes the attention mechanism through an interactive heatmap, showing how the model focuses on different English words while generating French translations.

🚀 Live Demo

Try the Application Here:

"🌐 Open Live Attention Visualizer" (https://en-fr-attention-gaurav2026.streamlit.app)

📌 Project Overview

The main objective of this project is to build an English-to-French Neural Machine Translation system and understand how attention mechanisms help sequence-to-sequence models generate translations.

The application allows users to:

- Enter an English sentence.
- Generate a French translation.
- Visualize attention weights using a heatmap.
- Understand which input words receive attention during translation.

🎯 Objectives

- Build a Neural Machine Translation model.
- Implement an LSTM Encoder-Decoder architecture.
- Implement Bahdanau Additive Attention.
- Train the model using a parallel English-French dataset.
- Evaluate translation performance using BLEU score.
- Visualize attention weights.
- Deploy an interactive web application.

📚 Dataset

Dataset: OPUS-100 English-French (en-fr)

The dataset contains parallel English and French sentence pairs.

Dataset preprocessing included:

- Loading English-French sentence pairs.
- Removing missing and invalid sentences.
- Cleaning and tokenizing text.
- Building English and French vocabularies.
- Converting words into numerical token IDs.
- Padding sequences for model training.

Dataset Statistics

Description| Count
Collected sentence pairs| 20,000
Cleaned sentence pairs| 14,175
Training samples| 11,340
Validation samples| 1,417
Testing samples| 1,418
English vocabulary| 22,252
French vocabulary| 24,962

🧠 Model Architecture

The project uses an LSTM Encoder-Decoder with Bahdanau Attention.

1. Encoder

- Uses an LSTM network.
- Reads the English input sentence.
- Converts input words into contextual hidden representations.

2. Bahdanau Attention

- Calculates attention scores between the decoder state and encoder outputs.
- Generates attention weights.
- Creates a context vector from the encoder outputs.
- Helps the decoder focus on relevant input words.

3. Decoder

- Uses an LSTM network.
- Generates French words one token at a time.
- Uses the attention context to improve translation generation.

Model Configuration

Parameter| Value
Architecture| LSTM Encoder-Decoder
Attention| Bahdanau Additive Attention
Embedding Dimension| 256
Hidden Dimension| 256
Dropout| 0.2
Training Epochs| 5
Total Parameters| 26,076,290
Training Device| NVIDIA Tesla T4 GPU

⚙️ Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Gradio
- Streamlit
- Hugging Face Hub
- Google Colab
- GitHub

📊 Model Training

The model was trained using Google Colab with an NVIDIA Tesla T4 GPU.

Training included:

1. Dataset preparation and preprocessing.
2. Vocabulary creation.
3. Encoder and decoder implementation.
4. Bahdanau attention implementation.
5. Training and validation.
6. Saving the trained model checkpoint.

The best validation loss achieved was 6.5297 at Epoch 3.

The trained model checkpoint was saved as:

"attention_model_complete.pth"

📈 Model Evaluation

The model was evaluated using the BLEU metric.

BLEU Score: 0.58

The score was calculated on 200 test examples using SacreBLEU.

The current model produces basic translations, but its translation quality has limitations. Further training, hyperparameter tuning, and a larger training dataset could improve performance.

🔥 Attention Heatmap Visualization

One of the main features of this project is the Attention Heatmap.

The heatmap displays:

- English input words on the horizontal axis.
- Generated French output tokens on the vertical axis.
- Attention weights through color intensity.

This visualization helps demonstrate how the decoder focuses on different input words while generating each output token.

💻 Application Features

- Interactive English input.
- French translation generation.
- LSTM-based neural translation.
- Bahdanau attention mechanism.
- Attention heatmap visualization.
- Pretrained model loading from Hugging Face.
- Public web application deployment.

☁️ Model Hosting

The trained PyTorch model is hosted on Hugging Face.

Hugging Face Model Repository:

https://huggingface.co/gaurav9555/english-french-attention-model

The Streamlit application downloads the trained model checkpoint from this repository.

🌐 Deployment

The project was deployed using Streamlit Community Cloud.

Live Application:

https://en-fr-attention-gaurav2026.streamlit.app

The application provides a public interface where users can enter English sentences, view French translations, and explore attention heatmaps.

📂 Project Structure

english-french-attention-visualizer/
│
├── app.py
│   └── Streamlit application
│
├── requirements.txt
│   └── Project dependencies
│
├── README.md
│   └── Project documentation
│
└── attention_model_complete.pth
    └── Trained model checkpoint

Note: The trained checkpoint is hosted on Hugging Face and downloaded by the application when required. It does not need to be stored in the GitHub repository.

🛠️ How to Run Locally

Step 1: Clone the Repository

git clone YOUR_GITHUB_REPOSITORY_URL

Step 2: Open the Project Folder

cd english-french-attention-visualizer

Step 3: Install Dependencies

pip install -r requirements.txt

Step 4: Run the Application

streamlit run app.py

The application will open in your local browser.

🔮 Future Improvements

- Train the model for more epochs.
- Improve translation accuracy.
- Use subword tokenization.
- Experiment with Transformer architecture.
- Evaluate on a larger test dataset.
- Improve attention visualization and interface.

👨‍💻 Author

Gaurav

Machine Learning | Deep Learning | Natural Language Processing

⭐ Acknowledgement

- OPUS-100 Dataset
- PyTorch
- Hugging Face
- Google Colab
- Streamlit Community Cloud

---

⭐ If you find this project useful, feel free to explore the repository and try the live application!
