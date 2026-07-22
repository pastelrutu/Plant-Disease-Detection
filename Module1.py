import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten

def load_dataset(path):
    images=[]
    labels=[]
    classes=os.listdir(path)
    print(classes)
    print("Total Classes: ",len(classes))
    for folder in classes:
        folder_path=os.path.join(path,folder)
        print(folder,":",len(os.listdir(folder_path)))
        for image_name in os.listdir(folder_path):
            image_path=os.path.join(folder_path, image_name)
            image=cv2.imread(image_path)
            image=cv2.resize(image,(128,128))
            images.append(image)
            labels.append(folder)
    return images,labels

#Training Dataset============

train_path= r"C:/Users/mrutu/OneDrive/Desktop/Plant_Disease_Detection/archive/Train/Train"
images,labels=load_dataset(train_path)

print("Train Images:",len(images))
print("Train Labels:",len(labels))

x_train=np.array(images)
x_train=x_train/255.0
print("Minimum Pixel Value: ",x_train.min())
print("Maximum Pixel Value: ",x_train.max())

le=LabelEncoder()
y_train=le.fit_transform(labels)


#Testing
test_path=r"C:/Users/mrutu/OneDrive/Desktop/Plant_Disease_Detection/archive/Test/Test"
test_images,test_labels=load_dataset(test_path)

print("Test Images:",len(test_images))
print("Test Labels:",len(test_labels))

x_test=np.array(test_images)
x_test=x_test/255.0
y_test=le.transform(test_labels)



#Model CNN Section====

model=Sequential([
    Conv2D(32, kernel_size=(3,3), activation="relu", input_shape=(128,128,3)),
    MaxPooling2D(pool_size=(2,2)),        
    Conv2D(64,activation="relu", kernel_size=(3,3)),
    MaxPooling2D(pool_size=(2,2)),  
    Flatten(),
    Dense(128,activation="relu"),
    Dense(3,activation="softmax")
])

#Compile & Fit Model ======
model.summary()
model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
model.fit(x_train,y_train,epochs=10)

test_loss,test_accuracy=model.evaluate(x_test,y_test)
print("Test Loss :", test_loss)
print("Test Accuracy :", test_accuracy)

#predicting by one image

image=cv2.imread(r"C:/Users/mrutu/OneDrive/Desktop/Plant_Disease_Detection/archive/Test/Test/Powdery/9e0ba1619bdf4943.jpg")
image=cv2.resize(image,(128,128))
image=image/255.0
image=np.expand_dims(image,axis=0)
prediction=model.predict(image)
predicted_class=np.argmax(prediction)
print("Prediction Probabilities: ",prediction)
print("Predicted Disease: ",le.inverse_transform([predicted_class])[0])

#Saving model

model.save("Plant_Disease_Detection_Model.keras")
print("Model Saved Successfully!")