from django.shortcuts import render
from django.http import HttpResponse
import matplotlib.pyplot as plt
import io, base64, os
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.neural_network import MLPRegressor
from math import sqrt

from keras.models import Sequential
from keras.layers import (
    Dense, Dropout, Flatten, MaxPooling2D,
    Convolution2D, Bidirectional, GRU, RepeatVector, LSTM
)
from keras.callbacks import ModelCheckpoint

# ================= GLOBALS =================
rmse, maps = [], []
test_data, predict_data = None, None

# ================= DATASET LOAD =================
dataset = pd.read_csv('Dataset/passenger_flow.csv', nrows=5000)
Y = dataset['passenger_flow'].values.reshape(-1, 1)
dataset.drop(['date_time', 'is_holiday', 'passenger_flow'], axis=1, inplace=True)

# Encode categorical columns
for col in dataset.columns:
    if dataset[col].dtype == 'object':
        le = LabelEncoder()
        dataset[col] = le.fit_transform(dataset[col].astype(str))

dataset.fillna(0, inplace=True)

X = dataset.values

# Scaling
scaler_X = MinMaxScaler()
scaler_Y = MinMaxScaler()

X = scaler_X.fit_transform(X)
Y = scaler_Y.fit_transform(Y)

# CNN input shape
X = X.reshape(X.shape[0], X.shape[1], 1, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# ================= METRICS FUNCTION =================
def calculateMetrics(algorithm, predict, test_labels):
    rmse_value = sqrt(mean_squared_error(test_labels, predict))
    map_value = mean_absolute_error(test_labels, predict)

    rmse.append(rmse_value)
    maps.append(map_value)

    predict = scaler_Y.inverse_transform(predict.reshape(-1, 1)).ravel()
    test_label = scaler_Y.inverse_transform(test_labels).ravel()

    predict = predict[:200]
    test_label = test_label[:200]

    plt.figure(figsize=(5, 3))
    plt.plot(test_label, color='red', label='True')
    plt.plot(predict, color='green', label='Predicted')
    plt.title(algorithm)
    plt.legend()
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()

    img_b64 = base64.b64encode(buf.getvalue()).decode()
    return img_b64, test_label, predict, rmse_value, map_value

# ================= TRAIN AFFN (CNN + BiGRU) =================
def TrainAFFN(request):
    if request.method == 'GET':
        global rmse, maps

        model = Sequential()
        model.add(Convolution2D(
            32, (1,1), activation='relu',
            input_shape=(X_train.shape[1], X_train.shape[2], X_train.shape[3])
        ))
        model.add(MaxPooling2D((1,1)))
        model.add(Convolution2D(32, (1,1), activation='relu'))
        model.add(MaxPooling2D((1,1)))
        model.add(Flatten())
        model.add(RepeatVector(2))
        model.add(Bidirectional(
            GRU(32, activation='relu', reset_after=False)
        ))
        model.add(Dense(256, activation='relu'))
        model.add(Dense(1))

        model.compile(optimizer='adam', loss='mean_squared_error')

        os.makedirs("model", exist_ok=True)
        weight_path = "model/affn_weights.hdf5"

        # ---------- IF–ELSE FOR TRAIN / LOAD ----------
        if not os.path.exists(weight_path):
            checkpoint = ModelCheckpoint(
                weight_path,
                save_best_only=True,
                verbose=1
            )
            model.fit(
                X_train, y_train,
                epochs=50,
                batch_size=8,
                validation_data=(X_test, y_test),
                callbacks=[checkpoint],
                verbose=1
            )
        else:
            model.load_weights(weight_path)

        # ---------- PREDICTION ----------
        predict = model.predict(X_test)

        # ---------- METRICS ----------
        img_b64, _, _, rmse_val, map_val = calculateMetrics(
            "Propose AFFN (EMGC-GRU)", predict, y_test
        )

        # ---------- SEND RMSE & MAP IMMEDIATELY ----------
        context = {
            'img': img_b64,
            'algo': 'Propose AFFN (EMGC-GRU)',
            'rmse': rmse_val,
            'map': map_val
        }

        return render(request, 'ViewResult.html', context)

# ================= TRAIN LSTM =================
def TrainLSTM(request):
    if request.method == 'GET':
        global test_data, predict_data

        model = Sequential()
        model.add(Convolution2D(
            32, (1,1), activation='relu',
            input_shape=(X_train.shape[1], X_train.shape[2], X_train.shape[3])
        ))
        model.add(MaxPooling2D((1,1)))
        model.add(Flatten())
        model.add(RepeatVector(2))
        model.add(LSTM(64, activation='relu'))
        model.add(Dense(256, activation='relu'))
        model.add(Dense(1))

        model.compile(optimizer='adam', loss='mean_squared_error')

        os.makedirs("model", exist_ok=True)
        weight_path = "model/extension_weights.hdf5"

        # ---------- IF–ELSE FOR TRAIN / LOAD ----------
        if not os.path.exists(weight_path):
            checkpoint = ModelCheckpoint(
                weight_path,
                save_best_only=True,
                verbose=1
            )
            model.fit(
                X_train, y_train,
                epochs=50,
                batch_size=8,
                validation_data=(X_test, y_test),
                callbacks=[checkpoint],
                verbose=1
            )
        else:
            model.load_weights(weight_path)

        # ---------- PREDICTION ----------
        predict = model.predict(X_test)

        # ---------- METRICS ----------
        img_b64, test_data, predict_data, rmse_val, map_val = calculateMetrics(
            "Extension AFFN (EMGC-LSTM)", predict, y_test
        )

        # ---------- SEND RMSE & MAP IMMEDIATELY ----------
        context = {
            'img': img_b64,
            'algo': 'Extension AFFN (EMGC-LSTM)',
            'rmse': rmse_val,
            'map': map_val
        }

        return render(request, 'ViewResult.html', context)

# ================= TRAIN MLP =================
def TrainMLP(request):
    if request.method == 'GET':
        Xtr = X_train.reshape(X_train.shape[0], -1)
        Xte = X_test.reshape(X_test.shape[0], -1)

        mlp = MLPRegressor()
        mlp.fit(Xtr, y_train.ravel())

        # ---- FIX SHAPE (VERY IMPORTANT) ----
        predict = mlp.predict(Xte).reshape(-1, 1)

        # ---- METRICS ----
        img_b64, _, _, rmse_val, map_val = calculateMetrics(
            "Existing MLP", predict, y_test
        )

        # ---- SEND RMSE & MAP IMMEDIATELY ----
        context = {
            'img': img_b64,
            'algo': 'Existing MLP',
            'rmse': rmse_val,
            'map': map_val
        }

        return render(request, 'ViewResult.html', context)

# ================= GRAPHS =================
def Graphs(request):
    if request.method == 'GET':
        global rmse, maps, test_data, predict_data

        # ---- SAFETY CHECK ----
        if len(rmse) == 0 or len(maps) == 0:
            return render(request, 'ViewResult.html', {
                'data': '<h3 style="color:red">No models executed yet</h3>'
            })

        rmse_vals = [float(x) for x in rmse]
        map_vals  = [float(x) for x in maps]

        # ---- TABLE ----
        output = '''
        <table border="1" align="center" width="100%">
            <tr>
                <th>Test Data Passenger Flow</th>
                <th>Extension Predicted Passenger Flow</th>
            </tr>
        '''

        if test_data is not None and predict_data is not None:
            for i in range(min(30, len(test_data))):
                output += f'''
                <tr>
                    <td>{float(test_data[i])}</td>
                    <td>{float(predict_data[i])}</td>
                </tr>
                '''
        else:
            output += '''
            <tr>
                <td colspan="2">No prediction data available</td>
            </tr>
            '''

        output += "</table><br>"

        # ---- FIXED: DYNAMIC ALGORITHM LABELS ----
        all_algorithms = [
            'Existing MLP',
            'Propose AFFN (EMGC-GRU)',
            'Extension AFFN (EMGC-LSTM)'
        ]

        algorithms = all_algorithms[:len(rmse_vals)]

        x = np.arange(len(algorithms))
        width = 0.35

        # ---- BAR GRAPH ----
        plt.figure(figsize=(8, 4))
        plt.bar(x - width/2, rmse_vals, width, label='RMSE')
        plt.bar(x + width/2, map_vals, width, label='MAP')

        plt.xticks(x, algorithms, rotation=15)
        plt.ylabel('Value')
        plt.title('All Algorithms RMSE & MAP Performance Graph')
        plt.legend()
        plt.tight_layout()

        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', bbox_inches='tight')
        plt.close()
        buffer.seek(0)

        img_b64 = base64.b64encode(buffer.read()).decode('utf-8')

        return render(request, 'ViewResult.html', {
            'data': output,
            'img': img_b64
        })

# ================= BASIC PAGES =================
def index(request):
    return render(request, 'index.html')

def Aboutus(request):
    return render(request, 'Aboutus.html')

def AdminLogin(request):
    return render(request, 'AdminLogin.html')

def LoadDataset(request):
    return render(request, 'LoadDataset.html')

# ================= ACTION HANDLERS =================
def AdminLoginAction(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')

        if username == "admin" and password == "admin":
            return render(request, 'AdminScreen.html', {'data': f'welcome {username}'})
        else:
            return render(request, 'AdminLogin.html', {'data': 'Invalid login details'})

def LoadDatasetAction(request):
    if request.method == 'POST':
        uploaded_file = request.FILES['t1']
        file_path = os.path.join("MetroApp/static", uploaded_file.name)

        if os.path.exists(file_path):
            os.remove(file_path)

        with open(file_path, "wb") as f:
            for chunk in uploaded_file.chunks():
                f.write(chunk)

        dataset = pd.read_csv(file_path, nrows=1000)

        output = '<table border=1 width=100%><tr>'
        for col in dataset.columns:
            output += f'<th>{col}</th>'
        output += '</tr>'

        for _, row in dataset.iterrows():
            output += '<tr>'
            for val in row:
                output += f'<td>{val}</td>'
            output += '</tr>'

        output += '</table>'
        return render(request, 'ViewResult.html', {'data': output})