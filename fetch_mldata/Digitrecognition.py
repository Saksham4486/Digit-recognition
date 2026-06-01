import numpy as np
import struct 
import matplotlib.pyplot as plt
import time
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
visualize_digit(0)
#extract digit 3 and 8
idx_train = np.where((y_train == 3) | (y_train == 8))[0]
idx_test  = np.where((y_test  == 3) | (y_test  == 8))[0]

X_train_bin = X_train[idx_train]
y_train_bin = (y_train[idx_train] == 8).astype(np.float32)
X_test_bin  = X_test[idx_test]
y_test_bin  = (y_test[idx_test]  == 8).astype(np.float32)
#initialize weights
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
def forward(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)
    return z1, a1, z2, a2

def backward(X, y, z1, a1, z2, a2, W2):
    m = X.shape[0]
    dz2 = a2 - y.reshape(-1, 1)
    dW2 = a1.T @ dz2 / m
    db2 = np.mean(dz2, axis=0, keepdims=True)
    dz1 = (dz2 @ W2.T) * sigmoid_derivative(z1)
    dW1 = X.T @ dz1 / m
    db1 = np.mean(dz1, axis=0, keepdims=True)
    return dW1, db1, dW2, db2
print("Training on 3 vs 8")
epochs=50
threshold=1e-4
prev_loss=float('inf')
start_time=time.time()
for epoch in range(epochs):
    perm = np.random.permutation(X_train_bin.shape[0])  
    X_shuffled = X_train_bin[perm]
    y_shuffled = y_train_bin[perm]

    for t, i in enumerate(range(X_shuffled.shape[0]), 1):  
        X_i = X_shuffled[i].reshape(1, -1)
        y_i = y_shuffled[i].reshape(1, -1)
        lr  = 1 / np.sqrt(t)
        z1, a1, z2, a2 = forward(X_i, W1, b1, W2, b2)
        dW1, db1, dW2, db2 = backward(X_i, y_i, z1, a1, z2, a2, W2)  
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2
    _, _, _, a2_full = forward(X_train_bin, W1, b1, W2, b2)
    loss = binary_cross_entropy(y_train_bin, a2_full)
    print(f"Epoch {epoch+1}, Loss: {loss:.6f}")

    if abs(prev_loss - loss) < threshold:
        print(f"Early stopping at epoch {epoch+1}")
        break
    prev_loss = loss

training_time = time.time() - start_time
print(f"Training completed in {training_time:.2f} seconds")
def predict(X, W1, b1, W2, b2):
    _, _, _, a2 = forward(X, W1, b1, W2, b2)
    return (a2 >= 0.5).astype(int).flatten()

y_pred   = predict(X_test_bin, W1, b1, W2, b2)
accuracy = np.mean(y_pred == y_test_bin) * 100
print(f"Binary Test Accuracy: {accuracy:.2f}%")
def one_hot(y,num_class=10):
    m=y.shape[0]
    one_hot=np.zeros((m,num_class))
    one_hot[np.arange(m),y]=1
    return one_hot
y_train_mc=one_hot(y_train)
y_test_mc=one_hot(y_test)
#new weights for multi-class
np.random.seed(42)
input_size=784
hidden_size=100
output_size=10
W1_mc=np.random.randn(input_size,hidden_size)*0.01
b1_mc=np.zeros((1,hidden_size))
W2_mc=np.random.randn(hidden_size,output_size)*0.01
b2_mc=np.zeros((1,output_size))
def softmax(x):
    exp_x=np.exp(x-np.max(x,axis=1,keepdims=True))
    return exp_x/np.sum(exp_x,axis=1,keepdims=True)
def cross_entropy(y_true,y_pred):
    m=y_true.shape[0]
    y_pred=np.clip(y_pred,1e-7,1-1e-7)
    return -np.mean(np.sum(y_true*np.log(y_pred),axis=1))
def forward_mc(X, W1, b1, W2, b2):
    Z1 = X @ W1 + b1
    A1 = sigmoid(Z1)
    Z2 = A1 @ W2 + b2
    A2 = softmax(Z2)  #softmax instead of signoid
    return Z1, A1, Z2, A2      
def backward_mc(X, y, Z1, A1, Z2, A2, W2):
    m = X.shape[0]
    dZ2 = A2 - y
    dW2 = A1.T @ dZ2 / m
    db2 = np.mean(dZ2, axis=0, keepdims=True)
    dZ1 = (dZ2 @ W2.T) * sigmoid_derivative(Z1)
    dW1 = X.T @ dZ1 / m
    db1 = np.mean(dZ1, axis=0, keepdims=True)
    return dW1, db1, dW2, db2
print("Training multi-class classifier")
epochs=50
threshold=1e-4
prev_loss=float('inf')
start_time=time.time()
for epoch in range(epochs):
    perm       = np.random.permutation(X_train.shape[0])
    X_shuffled = X_train[perm]
    y_shuffled = y_train_mc[perm]
    for t in range(1, X_shuffled.shape[0] + 1):
        X_i = X_shuffled[t-1].reshape(1, -1)
        y_i = y_shuffled[t-1].reshape(1, -1)
        lr  = 1 / np.sqrt(t)
        z1, a1, z2, a2     = forward_mc(X_i, W1_mc, b1_mc, W2_mc, b2_mc)
        dW1, db1, dW2, db2 = backward_mc(X_i, y_i, z1, a1, z2, a2, W2_mc)
        W1_mc -= lr * dW1
        b1_mc -= lr * db1
        W2_mc -= lr * dW2
        b2_mc -= lr * db2
    _, _, _, a2_full = forward_mc(X_train, W1_mc, b1_mc, W2_mc, b2_mc)
    loss = cross_entropy(y_train_mc, a2_full)
    print(f"Epoch {epoch+1}, Loss: {loss:.6f}")
    if abs(prev_loss - loss) < threshold:
        print(f"Early stopping at epoch {epoch+1}")
        break
    prev_loss = loss
training_time_mc = time.time() - start_time
print(f"Training Time: {training_time_mc:.2f} seconds")
def predict_mc(X, W1, b1, W2, b2):
    _, _, _, a2 = forward_mc(X, W1, b1, W2, b2)
    return np.argmax(a2, axis=1)

y_pred_mc = predict_mc(X_test, W1_mc, b1_mc, W2_mc, b2_mc)
accuracy  = np.mean(y_pred_mc == y_test) * 100
print(f"Multiclass Test Accuracy: {accuracy:.2f}%")