import os
import string
from flask import Flask, render_template, request, jsonify, url_for
import tensorflow as tf
import random
import json
import nltk
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing import image
from flask_cors import CORS
import keras.backend as K
from PIL import Image
import pickle
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model


app = Flask(__name__)
CORS(app)

# nltk.download('punkt')
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')
@app.route('/')
@app.route('/home')
def home():
    image_path = 'img/logo.png'
    amalia = 'team/amalia.jpg'
    amira = 'team/amira.jpg'
    dea = 'team/dea.jpg'
    dina = 'team/dina.jpg'
    dwisa = 'team/dwisa.jpg'
    fitri = 'team/fitri.jpg'
    with open('dataset/dataProduk.json', 'r') as file:
        data = json.load(file)
    
    max_data = 2
    limited_data = data['produk'][:max_data] 
    
    return render_template('index.html', title='Home', image_path=image_path, data=limited_data, amalia=amalia, amira=amira, dea=dea, dina=dina, dwisa=dwisa, fitri=fitri)

with open('dataset/dataProduk.json', 'r') as file:
    data_produk = json.load(file)

def fetch_products_by_category(category):
    if not category:
        all_products = []
        for produk in data_produk['produk']:
            all_products.extend(produk['rekomendasi'])
        return all_products
    else:
        for produk in data_produk['produk']:
            if produk['kategori'] == category:
                return produk['rekomendasi']
    return []


@app.route('/kategori', methods=['GET'])
def kategori():
    image_path = 'img/logo.png'
    return render_template('kategori.html', image_path=image_path)

@app.route('/produk', methods=['GET'])
def get_products_by_category():
    category = request.args.get('category')
    
    # Jika tidak ada kategori yang dipilih, tampilkan semua produk
    if not category:
        all_products = []
        for produk in data_produk['produk']:
            all_products.extend(produk['rekomendasi'])
        
        html_products = ""
        for product in all_products:
            image_src = url_for('static', filename=product['gambar'])
            html_products += f"""
                <div class="max-w-md mx-auto bg-white rounded-xl shadow-md overflow-hidden">
                    <img class="h-48 w-full object-cover" src="{image_src}" alt="Gambar Produk">
                    <div class="p-6">
                        <h3 class="text-lg font-semibold text-gray-900 mb-2">{product['nama']}</h3>
                        <p class="text-gray-500">{product['deskripsi']}</p>
                    </div>
                </div>
            """
        return html_products
    
    # Jika kategori dipilih, ambil produk sesuai kategori tersebut
    else:
        products = fetch_products_by_category(category)
        html_products = ""
        for product in products:
            image_src = url_for('static', filename=product['gambar'])
            html_products += f"""
                <div class="max-w-md mx-auto bg-white rounded-xl shadow-md overflow-hidden">
                    <img class="h-48 w-full object-cover" src="{image_src}" alt="Gambar Produk">
                    <div class="p-6">
                        <h3 class="text-lg font-semibold text-gray-900 mb-2">{product['nama']}</h3>
                        <p class="text-gray-500">{product['deskripsi']}</p>
                    </div>
                </div>
            """
        return html_products



model_text = load_model('chat.h5')
with open('label_encoder.pkl', 'rb') as le_file:
    le = pickle.load(le_file)


# Load model CNN
model = tf.keras.models.load_model('model.h5')
# Importing the dataset
with open('dataset/dataset.json') as content:
    data1 = json.load(content)
inputs = []
kategori_list = []
jawaban = {}
words = []
classes = []
documents = []
ignore_words = ['?', '!']
responses = {}

for intent in data1['masalah_kulit']:
    if 'kategori' in intent and 'jawaban' in intent:
        responses[intent['kategori']] = intent['jawaban']
        if 'pertanyaan' in intent:
            for question in intent['pertanyaan']:
                inputs.append(question)
                kategori = intent['kategori']
                kategori_list.append(kategori)
                w = nltk.word_tokenize(question)
                words.extend(w)
                documents.append((w, kategori))
                if kategori not in classes:
                    classes.append(kategori)

# Sort the classes list
classes.sort()

data = pd.DataFrame({"pertanyaan": inputs, "kategori": kategori_list})
data['patterns'] = data['kategori'].apply(lambda wrd: [ltrs.lower() for ltrs in wrd if ltrs not in string.punctuation])
data['patterns'] = data['kategori'].apply(lambda wrd: ''.join(wrd))

tokenizer = Tokenizer(num_words=2000)
tokenizer.fit_on_texts(data['patterns'])

max_sequence_length = 3

def save_image(image_file):
    if not os.path.exists('static/inputan/'):
        os.makedirs('static/inputan/')
    image_path = os.path.join('static/inputan/', image_file.filename)
    image_file.save(image_path)
    return image_path

def preprocess_input(text):
    lemmatizer = WordNetLemmatizer()
    text = [lemmatizer.lemmatize(w.lower()) for w in text if w not in string.punctuation]
    text = ''.join(text)
    return text

classes_image = ['bekas_jerawat', 'berminyak', 'breakout', 'dermatitis_&_eksem', 'eczema', 'hiperpigmentasi', 'jerawat', 'kerutan', 'komedo', 'kulit_kering', 'kusam', 'milia', 'penuaan_dini', 'pori_pori_besar', 'pori_pori_tersumbat', 'rosacea', 'sensitif_&_alergi', 'stretch_mark']
def upload_and_predict(img_path):
    img = Image.open(img_path).resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = img_array.reshape(1, 224, 224, 3)

    predictions = model.predict(img_array)
    predicted_class = int(np.argmax(predictions))
    predicted_category = classes_image[predicted_class]

    response = get_response_img(predicted_category)
    K.clear_session()
    return response

def get_response_img(category):

    print("cek data kategori", responses)
    if category in responses:
        response_text = random.choice(responses[category])
    else:
        response_text = "Maaf, saya tidak mengerti pertanyaan Anda."

    response = {
        "responses": response_text,
        "rekomendasi": [],
        "produk": []
    }

    response_data = next((item for item in data1['masalah_kulit'] if item["kategori"] == category), None)
    if response_data:
        response["rekomendasi"] = response_data.get("rekomendasi", [])
        response["produk"] = response_data.get("produk", [])

    return response

@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    image_path = save_image(file)
    return jsonify({"image_path": image_path})

@app.route("/get/chatbot", methods=["GET"])
def apiDeteksi():
    try:
        prediction_input = request.args.get('prediction_input')
        if os.path.isfile(prediction_input):
            res = upload_and_predict(prediction_input)
        else:
            user_input = request.args.get('user_input')
            processed_input = preprocess_input(user_input)
            prediction_input = tokenizer.texts_to_sequences([processed_input])
            prediction_input = pad_sequences(prediction_input, maxlen=max_sequence_length)
            output = model_text.predict(prediction_input)
            output = output.argmax()
            response_tag = le.inverse_transform([output])[0]
            res = get_response(response_tag)
    except Exception as e:
        res = {"patterns": [], "responses": "gagal " + str(e)}

    return jsonify(res)

@app.route("/get/chatbot/text", methods=["POST"])
def apiDeteksiText():
    try:
        user_input = request.json.get('user_input')
        processed_input = preprocess_input(user_input)
        prediction_input = tokenizer.texts_to_sequences([processed_input])
        prediction_input = pad_sequences(prediction_input, maxlen=max_sequence_length)
        output = model_text.predict(prediction_input)
        output = output.argmax()
        response_tag = le.inverse_transform([output])[0]
        res = get_response(response_tag)
    except Exception as e:
        res = {"patterns": [], "responses": "gagal " + str(e)}

    return jsonify(res)

@app.route("/get/chatbot/image", methods=["GET"])
def apiDeteksiImage():
    try:
        prediction_input = request.args.get('prediction_input')
        res = upload_and_predict(prediction_input)
    except Exception as e:
        res = {"patterns": [], "responses": "gagal " + str(e)}

    return jsonify(res)

def get_response(category):
    if category in responses:
        response_text = random.choice(responses[category])
    else:
        response_text = "Maaf, saya tidak mengerti pertanyaan Anda."

    response = {
        "patterns": [],
        "responses": response_text,
        "rekomendasi": [],
        "produk": []
    }

    response_data = next((item for item in data1['masalah_kulit'] if item["kategori"] == category), None)
    if response_data:
        response["rekomendasi"] = response_data.get("rekomendasi", [])
        response["produk"] = response_data.get("produk", [])

    return response

if __name__ == '__main__':
    app.run(debug=True)
