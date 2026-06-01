import numpy as np
import struct 
import matplotlib.pyplot as plt
def load_images(filepath):
    with open(filepath,'rb') as f:
        magic,num,rows,cols=struct.unpack('>IIII',f.read(16))
        image=np.frombuffer(f.read(),dtype=np.uint8)
        image=image.reshape(num,rows*cols)
    return image
def load_labels(filepath):
    with open(filepath,'rb')as f:
        magic,num=struct.unpack('>II',f.read(8))
        labels=np.frombuffer(f.read(),dtype=np.uint8)
    return labels
#load all the filestrain-images.idx3-ubyte
X_train=load_images(r'C:\Users\saksh\OneDrive\Desktop\Digit recognition\fetch_mldata\train-images.idx3-ubyte')
y_train=load_labels(r'C:\Users\saksh\OneDrive\Desktop\Digit recognition\fetch_mldata\train-labels.idx1-ubyte')
X_test=load_images(r'C:\Users\saksh\OneDrive\Desktop\Digit recognition\fetch_mldata\t10k-images.idx3-ubyte')
y_test=load_labels(r'C:\Users\saksh\OneDrive\Desktop\Digit recognition\fetch_mldata\t10k-labels.idx1-ubyte')
#normalize pixel value to [0,1]
X_train=X_train.astype(np.float32)/255.0
X_test=X_test.astype(np.float32)/255.0  

print(X_train.shape)
print(y_train.shape)
print(X_test.shape)
print(y_test.shape)

def visualize_digit(index):
    img=X_train[index].reshape(28,28)
    plt.imshow(img,cmap='gray')
    plt.title(f'Label: {y_train[index]}')
    plt.axis('off')
    plt.show()
visualize_digit(9)
np.random.seed(42)
input_size=784
hidden_size=128
output_size=1
W1=np.random.randn(input_size,hidden_size)*0.01
b1=np.zeros((1,hidden_size))
W2=np.random.randn(hidden_size,output_size)*0.01
b2=np.zeros((1,output_size))
#Activation function
def sigmoid(x):
    return 1/(1+np.exp(-x))
def sigmoid_derivative(x):
    s=sigmoid(x)
    return s*(1-s)
def binary_cross_entropy(y_true,y_pred):
    m=y_true.shape[0]
    y_pred=np.clip(y_pred,1e-7,1-1e-7)
    return -np.mean(y_true*np.log(y_pred)+(1-y_true)*np.log(1-y_pred))
