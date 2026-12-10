import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from huggingface_hub import hf_hub_download

st.set_page_config(
    page_title="English-French Attention Visualizer",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 English to French Machine Translation")
st.subheader("Interactive Bahdanau Attention Visualizer")

DEVICE = torch.device("cpu")
PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3
DROPOUT = 0.2

@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="gaurav9555/english-french-attention-model",
        filename="attention_model_complete.pth"
    )

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    english_vocab = checkpoint["english_vocab"]
    french_vocab = checkpoint["french_vocab"]
    french_idx_to_word = checkpoint["french_idx_to_word"]

    embedding_dim = checkpoint["embedding_dim"]
    hidden_dim = checkpoint["hidden_dim"]

    class Encoder(nn.Module):
        def __init__(self, input_size, embedding_dim, hidden_dim):
            super().__init__()
            self.embedding = nn.Embedding(
                input_size, embedding_dim, padding_idx=PAD_IDX
            )
            self.dropout = nn.Dropout(DROPOUT)
            self.lstm = nn.LSTM(
                embedding_dim, hidden_dim, batch_first=True
            )

        def forward(self, source):
            embedded = self.dropout(self.embedding(source))
            outputs, (hidden, cell) = self.lstm(embedded)
            return outputs, hidden, cell

    class BahdanauAttention(nn.Module):
        def __init__(self, hidden_dim):
            super().__init__()
            self.encoder_projection = nn.Linear(
                hidden_dim, hidden_dim, bias=False
            )
            self.decoder_projection = nn.Linear(
                hidden_dim, hidden_dim, bias=False
            )
            self.energy = nn.Linear(hidden_dim, 1, bias=False)

        def forward(self, decoder_hidden, encoder_outputs, mask):
            encoder_features = self.encoder_projection(encoder_outputs)
            decoder_features = self.decoder_projection(
                decoder_hidden
            ).unsqueeze(1)

            scores = self.energy(
                torch.tanh(encoder_features + decoder_features)
            ).squeeze(-1)

            scores = scores.masked_fill(~mask, -1e9)
            weights = F.softmax(scores, dim=1)

            context = torch.bmm(
                weights.unsqueeze(1), encoder_outputs
            ).squeeze(1)

            return context, weights

    class Decoder(nn.Module):
        def __init__(self, output_size, embedding_dim, hidden_dim):
            super().__init__()
            self.embedding = nn.Embedding(
                output_size, embedding_dim, padding_idx=PAD_IDX
            )
            self.dropout = nn.Dropout(DROPOUT)
            self.lstm = nn.LSTM(
                embedding_dim, hidden_dim, batch_first=True
            )
            self.attention = BahdanauAttention(hidden_dim)
            self.output_layer = nn.Linear(
                hidden_dim * 2, output_size
            )

        def forward_step(
            self, input_token, hidden, cell,
            encoder_outputs, source_mask
        ):
            embedded = self.dropout(self.embedding(input_token))
            decoder_output, (hidden, cell) = self.lstm(
                embedded, (hidden, cell)
            )

            context, weights = self.attention(
                decoder_output.squeeze(1),
                encoder_outputs,
                source_mask
            )

            combined = torch.cat(
                [decoder_output.squeeze(1), context], dim=1
            )

            prediction = self.output_layer(combined)

            return prediction, hidden, cell, weights

    encoder = Encoder(
        len(english_vocab), embedding_dim, hidden_dim
    )

    decoder = Decoder(
        len(french_vocab), embedding_dim, hidden_dim
    )

    class Seq2SeqAttention(nn.Module):
        def __init__(self, encoder, decoder):
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder

    model = Seq2SeqAttention(encoder, decoder)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model, english_vocab, french_idx_to_word


def translate_sentence(sentence, model, english_vocab, french_idx_to_word):
    sentence = " ".join(sentence.lower().strip().split())

    tokens = sentence.split()
    source_ids = [
        english_vocab.get(word, UNK_IDX) for word in tokens
    ] + [EOS_IDX]

    source_tensor = torch.tensor(
        [source_ids], dtype=torch.long
    ).to(DEVICE)

    words = []
    attention_list = []

    with torch.no_grad():
        encoder_outputs, hidden, cell = model.encoder(source_tensor)
        source_mask = source_tensor != PAD_IDX

        input_token = torch.tensor(
            [[SOS_IDX]], dtype=torch.long
        )

        for _ in range(25):
            prediction, hidden, cell, weights = (
                model.decoder.forward_step(
                    input_token,
                    hidden,
                    cell,
                    encoder_outputs,
                    source_mask
                )
            )

            predicted_id = prediction.argmax(dim=1).item()

            if predicted_id == EOS_IDX:
                break

            attention_list.append(
                weights.squeeze(0).cpu().numpy()
            )

            if predicted_id not in [PAD_IDX, SOS_IDX]:
                words.append(
                    french_idx_to_word.get(predicted_id, "<UNK>")
                )

            input_token = torch.tensor([[predicted_id]])

    return " ".join(words), attention_list, tokens + ["<EOS>"]


try:
    model, english_vocab, french_idx_to_word = load_model()
    st.success("Trained model loaded successfully!")

    user_input = st.text_area(
        "Enter an English sentence",
        "Hello, how are you?"
    )

    if st.button("Translate and Visualize Attention"):
        if not user_input.strip():
            st.warning("Please enter an English sentence.")
        else:
            with st.spinner("Translating..."):
                translation, attention, source_tokens = (
                    translate_sentence(
                        user_input,
                        model,
                        english_vocab,
                        french_idx_to_word
                    )
                )

            st.subheader("French Translation")
            st.write(translation if translation else "No translation generated.")

            if translation and attention:
                target_tokens = translation.split()
                matrix = np.array(attention[:len(target_tokens)])

                fig, ax = plt.subplots(
                    figsize=(
                        max(8, len(source_tokens) * 0.8),
                        max(4, len(target_tokens) * 0.6)
                    )
                )

                sns.heatmap(
                    matrix,
                    xticklabels=source_tokens,
                    yticklabels=target_tokens,
                    cmap="YlOrRd",
                    annot=True,
                    fmt=".2f",
                    ax=ax
                )

                ax.set_title("English-French Attention Heatmap")
                ax.set_xlabel("English Source Words")
                ax.set_ylabel("French Generated Words")
                plt.xticks(rotation=45, ha="right")
                plt.tight_layout()

                st.pyplot(fig)
                plt.close(fig)

except Exception as error:
    st.error("Unable to load the model or run translation.")
    st.exception(error)
