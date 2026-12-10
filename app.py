import os
import json
import pickle
import joblib
import cv2
import numpy as np
import imutils
import tensorflow as tf
from flask import Flask, render_template, request, flash, redirect
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model, Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPool2D, Dropout, Flatten, Dense
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input

def build_covid_model():
    model = Sequential()
    model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)))
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPool2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPool2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    model.add(Conv2D(128, (3, 3), activation='relu'))
    model.add(MaxPool2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    model.add(Flatten())
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(1, activation='sigmoid'))
    return model

def build_braintumor_model():
    model = Sequential()
    vgg = VGG16(include_top=False, weights=None, input_shape=(224, 224, 3))
    vgg._name = 'vgg16'
    model.add(vgg)
    model.add(Flatten(name='flatten_1'))
    model.add(Dropout(0.5, name='dropout_1'))
    model.add(Dense(1, activation='sigmoid', name='dense_1'))
    return model

def crop_imgs(set_name, add_pixels_value=0):
    set_new = []
    for img in set_name:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.erode(thresh, None, iterations=2)
        thresh = cv2.dilate(thresh, None, iterations=2)
        cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = imutils.grab_contours(cnts)
        c = max(cnts, key=cv2.contourArea)
        extLeft = tuple(c[c[:, :, 0].argmin()][0])
        extRight = tuple(c[c[:, :, 0].argmax()][0])
        extTop = tuple(c[c[:, :, 1].argmin()][0])
        extBot = tuple(c[c[:, :, 1].argmax()][0])
        ADD_PIXELS = add_pixels_value
        new_img = img[extTop[1]-ADD_PIXELS:extBot[1]+ADD_PIXELS,
                      extLeft[0]-ADD_PIXELS:extRight[0]+ADD_PIXELS].copy()
        set_new.append(new_img)
    return np.array(set_new)

def preprocess_imgs(set_name, img_size):
    set_new = []
    for img in set_name:
        img = cv2.resize(img, dsize=img_size, interpolation=cv2.INTER_CUBIC)
        set_new.append(preprocess_input(img))
    return np.array(set_new)

def last_conv_layer(model):
    found = None
    def walk(m):
        nonlocal found
        for layer in getattr(m, "layers", []):
            if layer.__class__.__name__ == "Conv2D":
                found = layer
            if hasattr(layer, "layers"):
                walk(layer)
    walk(model)
    return found

def grad_cam_overlay(model, img_batch, original_bgr, save_path):
    try:
        if model is None or original_bgr is None:
            return None, "A highlight map could not be generated for this image."

        x = tf.convert_to_tensor(img_batch, dtype=tf.float32)

        def forward(tensor):
            h = tensor
            last_act = None
            def step(layers, h, last_act):
                for layer in layers:
                    if layer.__class__.__name__ == "InputLayer":
                        continue
                    nested = hasattr(layer, "layers") and layer.__class__.__name__ not in (
                        "Conv2D", "Dense", "Dropout", "Flatten", "Activation",
                        "MaxPooling2D", "MaxPool2D", "GlobalAveragePooling2D"
                    )
                    if nested:
                        h, last_act = step(layer.layers, h, last_act)
                    else:
                        h = layer(h, training=False)
                        if layer.__class__.__name__ == "Conv2D":
                            last_act = h
                return h, last_act
            return step(model.layers, h, last_act)

        with tf.GradientTape() as tape:
            preds, last_act = forward(x)
            if last_act is None:
                return None, "A highlight map could not be generated because the model's convolution layers were not reached."
            if isinstance(preds, (list, tuple)):
                preds = preds[0]
            score = preds[:, 0] if preds.shape[-1] == 1 else preds[:, tf.argmax(preds[0])]
            grads = tape.gradient(score, last_act)

        act = last_act[0]
        if grads is not None:
            weights = tf.reduce_mean(grads[0], axis=(0, 1))
            cam = tf.reduce_sum(act * weights, axis=-1).numpy()
            cam = np.maximum(cam, 0)
        else:
            cam = np.zeros((1,), dtype="float32")

        energy = tf.reduce_mean(tf.abs(act), axis=-1).numpy()
        if float(np.max(cam)) <= 1e-8:
            cam = energy
        else:
            cam = cam / (float(cam.max()) + 1e-8)
            energy = energy / (float(energy.max()) + 1e-8)
            cam = 0.8 * cam + 0.2 * energy

        cam = cam.astype("float32")
        lo = np.percentile(cam, 5)
        hi = np.percentile(cam, 99)
        cam = np.clip((cam - lo) / (hi - lo + 1e-8), 0, 1)
        cam = np.power(cam, 0.65)

        height, width = original_bgr.shape[:2]
        heat = cv2.resize(cam, (width, height))
        heat = cv2.GaussianBlur(heat, (0, 0), max(width, height) / 90.0)

        left = float(heat[:, : width // 2].sum())
        right = float(heat[:, width // 2 :].sum())
        total = left + right + 1e-8
        share = int(round(100 * max(left, right) / total))

        guide = (
            "The colored overlay is an approximate guide to the parts of the image "
            "that influenced the model most. It is not an exact outline of any finding. "
        )
        note = (
            " Left and right here refer to the image as displayed, which may not match "
            "the patient's own left and right sides. Please have a doctor review the scan."
        )

        if abs(left - right) / total < 0.08:
            side = (
                guide
                + "In this scan, the highlighted regions are spread fairly evenly, "
                "or sit near the center, rather than favoring one side."
                + note
            )
        elif left > right:
            side = (
                guide
                + "In this scan, the highlights lean toward the left half of the image, "
                "with roughly " + str(share) + "% of the highlighted area on that side. "
                "This is only a rough indication of where the model focused."
                + note
            )
        else:
            side = (
                guide
                + "In this scan, the highlights lean toward the right half of the image, "
                "with roughly " + str(share) + "% of the highlighted area on that side. "
                "This is only a rough indication of where the model focused."
                + note
            )

        heat_u8 = np.uint8(255 * np.clip(heat, 0, 1))
        color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(original_bgr, 0.55, color, 0.45, 0)
        ok = cv2.imwrite(save_path, overlay)
        if not ok:
            return None, side
        return os.path.basename(save_path), side
    except Exception as e:
        print("Map error:", type(e).__name__, e)
        return None, "A highlight map could not be generated for this image."

    
def _note(intro, heading, items, urgent, closing):
    bullets = "\n".join("• " + i for i in items)
    return f"{intro}\n\n{heading}\n{bullets}\n\n{urgent}\n\n{closing}"


def xai_note(disease, positive):
    SCREEN = "This is a screening result and not a medical diagnosis."

    fallback = {
        # ---------------- DIABETES ----------------
        ("diabetes", True): _note(
            "The model found these values to be more consistent with diabetes. Higher glucose and body mass index readings usually contribute most to this outcome. "
            "It is a precaution to act on, and a blood test is needed to confirm it.",
            "Recommended measures:",
            [
                "Book a fasting blood glucose or HbA1c test with a doctor.",
                "Reduce sugary drinks, sweets and refined foods.",
                "Eat regular, balanced meals with vegetables, whole grains and protein.",
                "Walk or exercise for about 30 minutes on most days.",
                "Keep track of your weight and any new symptoms.",
            ],
            "See a doctor soon if you have excessive thirst, frequent urination, unusual tiredness, blurred vision or wounds that heal slowly. "
            "Do not start or stop any medicine based on this result.",
            SCREEN,
        ),
        ("diabetes", False): _note(
            "The model did not find these values consistent with diabetes, which is reassuring. "
            "A normal screening does not replace a laboratory test, particularly if diabetes runs in your family.",
            "How to keep your risk low:",
            [
                "Follow a balanced diet and limit sugary drinks and sweets.",
                "Stay physically active with a regular walking or exercise routine.",
                "Maintain a healthy body weight.",
                "Have your blood glucose checked once a year.",
            ],
            "Ask for a test sooner if you notice sudden thirst, frequent urination, blurred vision or unexplained weight change.",
            SCREEN,
        ),

        # ---------------- BREAST CANCER ----------------
        ("breastcancer", True): _note(
            "The entered measurements were more consistent with a malignant pattern than a benign one. "
            "This is not a biopsy result, and a clinical examination often shows a different picture. "
            "It is best treated as a reason to get checked promptly.",
            "Recommended measures:",
            [
                "Consult a doctor or breast specialist at the earliest.",
                "Take your reports and these readings with you.",
                "Ask about confirmatory tests such as a mammogram, ultrasound or biopsy.",
                "Do not delay evaluation of any new lump, nipple change or skin dimpling.",
                "Avoid deciding on treatment from this page.",
            ],
            "Seek medical attention promptly if you notice a growing lump, nipple discharge, skin puckering or persistent pain in the area.",
            SCREEN,
        ),
        ("breastcancer", False): _note(
            "The entered measurements were more consistent with a benign finding, which is reassuring. "
            "A screening result cannot guarantee that a lump is harmless, so continued awareness still matters.",
            "How to keep your risk low:",
            [
                "Attend routine screening at the age your doctor recommends.",
                "Get to know what is normal for you and examine yourself regularly.",
                "Maintain a healthy weight and stay physically active.",
                "Limit alcohol and avoid smoking.",
            ],
            "Get checked promptly for a new lump, nipple discharge, skin puckering or any change that does not settle.",
            SCREEN,
        ),

        # ---------------- HEART DISEASE ----------------
        ("heartdisease", True): _note(
            "The model found these values to be more consistent with heart disease. Chest-pain type, exercise-related changes and thallium results usually matter most in this dataset. "
            "Please take it as a prompt to have your heart checked.",
            "Recommended measures:",
            [
                "Consult a doctor or cardiologist soon for an ECG and further tests.",
                "Avoid heavy exertion until you have been evaluated.",
                "Stop smoking and reduce salt, fried and processed foods.",
                "Monitor your blood pressure and keep a note of any symptoms.",
                "Take your medical history and these values to the appointment.",
            ],
            "Seek emergency care immediately for severe chest pain, pain spreading to the arm or jaw, sweating, fainting or sudden breathlessness.",
            SCREEN,
        ),
        ("heartdisease", False): _note(
            "The model did not find these values consistent with heart disease, which is reassuring. "
            "It cannot rule out every heart condition, so new symptoms should still be taken seriously.",
            "How to keep your heart healthy:",
            [
                "Avoid smoking and limit alcohol.",
                "Exercise regularly, such as brisk walking most days.",
                "Eat a heart-healthy diet that is low in salt and saturated fat.",
                "Keep blood pressure and cholesterol within the range your doctor advises.",
                "Manage stress and get enough sleep.",
            ],
            "Seek urgent care for crushing chest pain, fainting or breathlessness at rest.",
            SCREEN,
        ),

        # ---------------- PNEUMONIA ----------------
        ("pneumonia", True): _note(
            "The model found patterns in this chest X-ray that are commonly associated with pneumonia, a lung infection that can inflame the air sacs and fill them with fluid. "
            "It is advisable to have this checked by a doctor.",
            "Recommended measures:",
            [
                "Consult a doctor soon for an examination and confirmation.",
                "Rest well and drink plenty of fluids.",
                "Avoid smoke, dust and polluted air.",
                "Monitor your temperature and breathing.",
                "Do not take antibiotics without a prescription.",
            ],
            "Seek urgent care for difficulty breathing, chest pain, a persistent high fever, confusion or bluish lips.",
            SCREEN,
        ),
        ("pneumonia", False): _note(
            "The model did not find patterns associated with pneumonia in this chest X-ray, which is reassuring. "
            "A clear result does not rule out every chest illness.",
            "How to lower your risk:",
            [
                "Keep vaccinations up to date, including flu and pneumococcal vaccines if advised.",
                "Wash your hands regularly.",
                "Avoid cigarette smoke and polluted air.",
                "Eat well, rest enough and stay active.",
            ],
            "See a doctor if a cough lasts more than a week, or if you develop a high fever or shortness of breath.",
            SCREEN,
        ),

        # ---------------- COVID ----------------
        ("covid", True): _note(
            "The model found patterns in this chest X-ray that are more consistent with Covid-19 than with a normal scan. "
            "An X-ray cannot confirm infection, so a laboratory test is recommended.",
            "Recommended measures:",
            [
                "Get a confirmatory test (RT-PCR or rapid antigen) at a clinic.",
                "Isolate from others and wear a mask until you have a result.",
                "Rest and drink plenty of fluids.",
                "Monitor your temperature, oxygen level and breathing.",
                "Inform close contacts if the test is positive.",
            ],
            "Seek urgent care if breathing becomes difficult, chest pain develops or the lips appear blue.",
            SCREEN,
        ),
        ("covid", False): _note(
            "The model did not find patterns consistent with Covid-19 in this chest X-ray, which is reassuring. "
            "Many mild cases still show a normal X-ray, so this cannot confirm that you are free of the virus.",
            "How to avoid infection:",
            [
                "Stay up to date with vaccination.",
                "Keep rooms well ventilated.",
                "Wash your hands often and wear a mask in crowded places.",
                "Stay home when you are unwell.",
            ],
            "Get a laboratory test if you have a fever, a new cough or a recent exposure, regardless of this result.",
            SCREEN,
        ),

        # ---------------- BRAIN TUMOR ----------------
        ("braintumor", True): _note(
            "The model found patterns in this MRI that are more consistent with a tumor than with a normal scan. "
            "Other conditions can look similar, and many brain tumors are treatable, especially when found early. "
            "Only a specialist can confirm the finding.",
            "Recommended measures:",
            [
                "Consult a neurologist or radiologist soon.",
                "Take the scan and any previous reports with you.",
                "Ask whether further imaging is needed.",
                "Keep a note of symptoms such as headaches, vision changes or seizures.",
                "Avoid driving or risky activities if you have had dizziness or a seizure, until a doctor advises otherwise.",
            ],
            "Seek emergency care for a sudden severe headache, a seizure, weakness on one side of the body or difficulty speaking.",
            SCREEN,
        ),
        ("braintumor", False): _note(
            "The model did not find signs of a tumor in this MRI, which is reassuring. "
            "A negative result can miss a very small or unusual change, so new symptoms should still be checked.",
            "How to protect your brain health:",
            [
                "Wear a helmet during cycling, riding and contact sports.",
                "Avoid smoking and keep a healthy lifestyle.",
                "Get enough sleep and manage stress.",
                "Have scans only when a doctor advises, to avoid unnecessary radiation exposure.",
            ],
            "Consult a doctor for headaches that are new, worsening or come with vomiting or vision changes, and keep any follow-up your doctor has asked for.",
            SCREEN,
        ),
    }
    return fallback[(disease, positive)]

print("Loading models...")

try:
    diabetes_model = pickle.load(open('models/diabetes.sav', 'rb'))
    print("Diabetes model operational.")
except Exception as e:
    print("Diabetes model error:", e)
    diabetes_model = None

try:
    breastcancer_model = joblib.load('models/cancer_model.pkl')
    print("Breast Cancer model operational.")
except Exception as e:
    print("Breast Cancer model error:", e)
    breastcancer_model = None

try:
    heart_model = pickle.load(open('models/heart_disease.pickle.dat', 'rb'))
    print("Heart Disease model operational.")
except Exception as e:
    print("Heart Disease model error:", e)
    heart_model = None

try:
    pneumonia_model = load_model('models/pneumonia_model.h5', compile=False)
    print("Pneumonia model operational.")
except Exception as e:
    print("Pneumonia model error:", e)
    pneumonia_model = None

try:
    covid_model = build_covid_model()
    covid_model.load_weights('models/covid.h5')
    print("Covid model operational.")
except Exception as e:
    try:
        covid_model = build_covid_model()
        covid_model.load_weights('models/covid.h5', by_name=True, skip_mismatch=True)
        print("Covid model operational (by_name).")
    except Exception as e2:
        print("Covid model error:", e2)
        covid_model = None

try:
    braintumor_model = build_braintumor_model()
    braintumor_model.load_weights('models/braintumor.h5')
    print("Brain Tumor model operational.")
except Exception as e:
    print("Brain Tumor model error:", e)
    braintumor_model = None

UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app = Flask(__name__)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = "secret key"

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    return render_template('homepage.html')

@app.route('/diabetes')
def diabetes():
    return render_template('diabetes.html')

@app.route('/breastcancer')
def breastcancer():
    return render_template('breastcancer.html')

@app.route('/heartdisease')
def heartdisease():
    return render_template('heartdisease.html')

@app.route('/pneumonia')
def pneumonia():
    return render_template('pneumonia.html')

@app.route('/covid')
def covid():
    return render_template('covid.html')

@app.route('/braintumor')
def braintumor():
    return render_template('braintumor.html')

@app.route('/resultd', methods=['POST'])
def resultd():
    firstname = request.form['firstname']
    lastname = request.form['lastname']
    gender = request.form['gender']
    age = request.form['age']
    try:
        input_data = np.array([[
            float(request.form['pregnancies']),
            float(request.form['glucose']),
            float(request.form['bloodpressure']),
            float(request.form['skin']),
            float(request.form['insulin']),
            float(request.form['bmi']),
            float(request.form['diabetespedigree']),
            float(age)
        ]])
        pred = diabetes_model.predict(input_data)[0]
    except Exception as e:
        flash("Error: " + str(e))
        return redirect(request.url)
    note = xai_note("diabetes", int(pred) == 1)
    return render_template('resultd.html', fn=firstname, ln=lastname, age=age, r=pred, gender=gender, note=note)

@app.route('/resultbc', methods=['POST'])
def resultbc():
    firstname = request.form['firstname']
    lastname = request.form['lastname']
    gender = request.form['gender']
    age = request.form['age']
    try:
        input_data = np.array([[
            float(request.form['concave_points_mean']),
            float(request.form['area_mean']),
            float(request.form['radius_mean']),
            float(request.form['perimeter_mean']),
            float(request.form['concavity_mean'])
        ]])
        pred = breastcancer_model.predict(input_data)[0]
    except Exception as e:
        flash("Error: " + str(e))
        return redirect(request.url)
    note = xai_note("breastcancer", int(pred) == 1)
    return render_template('resultbc.html', fn=firstname, ln=lastname, age=age, r=pred, gender=gender, note=note)

@app.route('/resulth', methods=['POST'])
def resulth():
    firstname = request.form['firstname']
    lastname = request.form['lastname']
    gender = request.form['gender']
    age = request.form['age']
    try:
        input_data = np.array([[
            float(request.form['nmv']),
            float(request.form['tcp']),
            float(request.form['eia']),
            float(request.form['thal']),
            float(request.form['op']),
            float(request.form['mhra']),
            float(age)
        ]])
        pred = heart_model.predict(input_data)[0]
    except Exception as e:
        flash("Error: " + str(e))
        return redirect(request.url)
    note = xai_note("heartdisease", int(pred) == 1)
    return render_template('resulth.html', fn=firstname, ln=lastname, age=age, r=pred, gender=gender, note=note)

@app.route('/resultp', methods=['POST'])
def resultp():
    firstname = request.form['firstname']
    lastname = request.form['lastname']
    gender = request.form['gender']
    age = request.form['age']
    file = request.files['file']
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        original = cv2.imread(filepath)
        img = cv2.resize(original, (150, 150))
        img = img.reshape(1, 150, 150, 3)
        img = img / 255.0
        pred = pneumonia_model.predict(img)
        pred = 1 if pred[0][0] > 0.5 else 0
        cam_name, side = grad_cam_overlay(
            pneumonia_model, img, original,
            os.path.join(app.config['UPLOAD_FOLDER'], "cam_" + filename)
        )
        note = xai_note("pneumonia", pred == 1)
        return render_template('resultp.html', filename=filename, cam=cam_name, side=side,
                               fn=firstname, ln=lastname, age=age, r=pred, gender=gender, note=note)
    flash('Allowed image types are png, jpg, jpeg')
    return redirect(request.url)

@app.route('/resultc', methods=['POST'])
def resultc():
    firstname = request.form['firstname']
    lastname = request.form['lastname']
    gender = request.form['gender']
    age = request.form['age']
    file = request.files['file']
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        original = cv2.imread(filepath)
        img = cv2.resize(original, (224, 224))
        img = img.reshape(1, 224, 224, 3)
        img = img / 255.0
        raw = float(covid_model.predict(img)[0][0])
        pred = 1 if raw < 0.5 else 0
        print("Covid raw score:", raw, "shown as", pred)
        cam_name, side = grad_cam_overlay(
            covid_model, img, original,
            os.path.join(app.config['UPLOAD_FOLDER'], "cam_" + filename)
        )
        note = xai_note("covid", pred == 1)
        return render_template('resultc.html', filename=filename, cam=cam_name, side=side,
                               fn=firstname, ln=lastname, age=age, r=pred, gender=gender, note=note)
    flash('Allowed image types are png, jpg, jpeg')
    return redirect(request.url)

@app.route('/resultbt', methods=['POST'])
def resultbt():
    firstname = request.form['firstname']
    lastname = request.form['lastname']
    gender = request.form['gender']
    age = request.form['age']
    file = request.files['file']
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        original = cv2.imread(filepath)
        try:
            cropped = crop_imgs([original])
            if len(cropped) == 0 or cropped[0].size == 0:
                raise ValueError("Crop failed")
            display = cv2.resize(cropped[0], (224, 224))
            prepared = preprocess_imgs([display], (224, 224))
        except Exception:
            display = cv2.resize(original, (224, 224))
            prepared = preprocess_input(display.astype(np.float32))
            prepared = np.expand_dims(prepared, axis=0)
        score = braintumor_model.predict(prepared)
        pred = 1 if score[0][0] > 0.5 else 0
        cam_name, side = grad_cam_overlay(
            braintumor_model, prepared, display,
            os.path.join(app.config['UPLOAD_FOLDER'], "cam_" + filename)
        )
        note = xai_note("braintumor", pred == 1)
        return render_template('resultbt.html', filename=filename, cam=cam_name, side=side,
                               fn=firstname, ln=lastname, age=age, r=pred, gender=gender, note=note)
    flash('Allowed image types are png, jpg, jpeg')
    return redirect(request.url)

@app.after_request
def add_header(response):
    response.headers['X-UA-Compatible'] = 'IE=Edge,chrome=1'
    response.headers['Cache-Control'] = 'public, max-age=0'
    return response

if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(debug=True)