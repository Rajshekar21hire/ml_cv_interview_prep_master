from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

# toy example
y_true = np.array([0,0,1,1,0,1,0,1,1,0])
y_pred = np.array([0,1,1,1,0,0,0,1,0,0])

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred)
rec = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred)

print('Accuracy:', acc)
print('Precision:', prec)
print('Recall:', rec)
print('F1-score:', f1)
print('Confusion matrix:\n', cm)

# save confusion matrix plot
fig, ax = plt.subplots()
im = ax.imshow(cm, cmap='Blues')
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, cm[i,j], ha='center', va='center')
fig.colorbar(im)
plt.title('Confusion Matrix')
plt.savefig(str(OUT / 'confusion_matrix.png'))
print('Saved confusion matrix to', OUT / 'confusion_matrix.png')
