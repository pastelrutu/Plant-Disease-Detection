import cv2
import os
import numpy as np
from tensorflow.keras.models import load_model

model=load_model("Plant_Disease_Detection_Model.keras")

classes = os.listdir(r"C:/Users/mrutu/OneDrive/Desktop/Plant_Disease_Detection/archive/Train/Train")
image_path=input("Enter Image Path: ")
image=cv2.imread(image_path)

if image is None:
    print("Invalid image path!")
    exit()

image=cv2.resize(image,(128,128))
image=image/255.0
image=np.expand_dims(image,axis=0)

prediction=model.predict(image)

predicted_class=np.argmax(prediction)

print("Prediction probabilities",prediction)
print("Predicted Disease: ",classes[predicted_class])