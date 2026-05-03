import joblib
import sys

header = ['State_Name', 'District_Name', 'Season', 'Crop'] 

class Question:
    def __init__(self,column,value):
        self.column =column
        self.value=value
    def match(self,example):
        val = example[self.column]
        return val == self.value
    def match2(self,example):
        if example == 'True' or example == 'true' or example == '1':
            return True
        else:
            return False
    def __repr__(self):
        return "Is %s %s %s?" %(
            header[self.column],"==",str(self.value))

def class_counts(Data):
    counts= {}
    for row in Data:
        label =row[-1]
        if label not in counts:
             counts[label] = 0
        counts[label] += 1
    return counts

class Leaf:
    def __init__(self,Data):
        self.predictions = class_counts(Data)

class Decision_Node:
    def __init__(self,question,true_branch,false_branch):
        self.question=question
        self.true_branch = true_branch
        self.false_branch = false_branch

sys.modules['__main__'].Question = Question
sys.modules['__main__'].Leaf = Leaf
sys.modules['__main__'].Decision_Node = Decision_Node

def test():
    try:
        model = joblib.load('ML/crop_prediction/filetest2.pkl')
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")

test()
