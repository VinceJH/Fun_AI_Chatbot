import os
import json 
import random 
import datetime

import nltk
import numpy as np
import torch 
import torch.nn as nn
import torch.nn.functional as f
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F


#nltk.download('punkt_tab')
# import nltk
# import ssl

# try:
#     _create_unverified_https_context = ssl._create_unverified_context
# except AttributeError:
#     pass
# else:
#     ssl._create_default_https_context = _create_unverified_https_context

# nltk.download()

#Model how our thing is gonna run 
# import ssl
# import nltk

# try:
#     _create_unverified_https_context = ssl._create_unverified_context
# except AttributeError:
#     pass
# else:
#     ssl._create_default_https_context = _create_unverified_https_context

# nltk.download('punkt')
# nltk.download('wordnet')
class ChatbotModel(nn.Module):

    #archetecture of the model we are gonna use
    def __init__(self, input_size, output_size):
        super(ChatbotModel, self).__init__()

        self.fc1 = nn.Linear(input_size, 128)# have some input size/array of numbers that is fed into 128 neural neurons
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)
        self.relu = nn.ReLU() #activation system
        self.dropout = nn.Dropout(0.5)
    #When we get an input how do we get to the output - forward propagation
    def forward(self, x):
        x = self.relu(self.fc1(x)) #calucalte weights, biases and apply relu to break linearity 
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)

        return x

#how we are gonna take the text and replace it with a list of numbers
class ChatbotAssistant():

    def __init__(self, intents_path, function_mappings = None):
        self.model = None
        self.intents_path = intents_path

        #lists to choose for outputs and to asign for probabilities
        #bottom 2 are used to turn sentence numbers into vocabulary
        self.documents = []
        self.vocabulary = []
        self.intents = []
        self.intents_responses = {}

        self.functions_mappings = function_mappings

        self.X = None
        self.y = None

    @staticmethod
    def tokenize_and_lemmatize(text):
        #instead of a lot of variations of the same word, reduce down to basic stem of the word

        #turning sentence, splitting it into individual words the turning those words into stemwords 
        lemmatizer = nltk.WordNetLemmatizer()

        words = nltk.word_tokenize(text)
        #lemmatize is reduce to words stem
        words = [lemmatizer.lemmatize(word.lower()) for word in words]

        return words
    #turning tokens (keywords) into numbers
    #bag of words method idea
    #coding process: have vocabulary of all possible words:
    #all these words can be considered indexes as well
    #sentence is a list where each position represents a words -> set them to 0s and 1s
    #i.e. set 0 for I, 1 for what, 1 for programing.set to zeros and ones for words in a sentence
    def bag_of_words(self, words):
        #check for every single word in vocabulary if word is present in list
        #checking if each word is words in collection
        return [1 if word in words else 0 for word in self.vocabulary]
    
    #get words for intense.json and present it
    def parse_intents(self):
        lemmatizer = nltk.WordNetLemmatizer()
        print("Intents file exists?", os.path.exists(self.intents_path))
        #looking for the intents file, loading it in as a dictionary
        if os.path.exists(self.intents_path):
            with open(self.intents_path, 'r') as f:
                intents_data = json.load(f)

            #iterate through all the dictionaries
            #if the dictionaries is tag and new, then append it to the new one
            for intent in intents_data['intents']:
                #tag occurs multiple times only do it once
                if intent['tag'] not in self.intents:
                    self.intents.append(intent['tag'])
                    #adding possible responses to this dictionary
                    self.intents_responses[intent['tag']] = intent['responses']

                for pattern in intent['patterns']:
                    pattern_words = self.tokenize_and_lemmatize(pattern)
                    self.vocabulary.extend(pattern_words)
                    self.documents.append((pattern_words, intent['tag']))
                print("Processing pattern:", pattern, "->", pattern_words)
                
            self.vocabulary = sorted(set(self.vocabulary)) #sorted list with unique words
    #turn into data we can use in our neural network
    def prepare_data(self):
        bags = []
        indices = []

        for document in self.documents:
            words = document[0]
            bag = self.bag_of_words(words) #turn words into zeros and ones
            #what is the position of the word in the index
            #the value goes here
            intent_index = self.intents.index(document[1])
            bags.append(bag)
            indices.append(intent_index)
        
        self.X = np.array(bags)#bags of words
        self.y = np.array(indices)#vectors of correct predictions
        # print("Documents:", len(self.documents))
        # print("Vocabulary:", len(self.vocabulary))
        # print("Intents:", len(self.intents))
        # print("X shape:", self.X.shape if self.X is not None else None)
        # print("y shape:", self.y.shape if self.y is not None else None)

    #train model with the data we get
    #learning rate is how quickly our model is gonna move in stepest design
    #batches is how many we are gonna process in parallel
    #epochs is how many times we are gonna see the same data
    def train_model(self, batch_size, lr, epochs):
        
        X_tensor = torch.tensor(self.X, dtype = torch.float32)#bag of words of all the different sentences
        y_tensor = torch.tensor(self.y, dtype= torch.long)#all the different words clasifications

        dataset = TensorDataset(X_tensor, y_tensor)
        if len(dataset) == 0:
            raise ValueError("Dataset is empty! Check if intents.json has valid patterns and responses.")
        loader = DataLoader(dataset, batch_size=batch_size,shuffle=True)

        #input size is what we feed into network
        self.model = ChatbotModel(self.X.shape[1], len(self.intents))

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr = lr)

        for epoch in range(epochs):
            running_loss = 0.0

            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                #calculate outputs of neural networks
                outputs = self.model(batch_X)#apply the model and get some outputs
                #we wanna know how wrong the outputs are now
                loss = criterion(outputs,batch_y) #what our model produces and watch we want it to produce (optimal true response) (outsputs vs batchy)
                #back propagate -> put it through the network to find direction of improvement for every thing in the network to see where it is wrong
                loss.backward()
                #take a step in the right direction
                optimizer.step() #how large step depends on learning rate. Rate small -> tiny step, large learning rate -> huge step
                #i.e. choose 0.01 for the learning rate
                running_loss += loss
            print(f"Epoch {epoch+1}: Loss: {running_loss / len(loader):.4f}")

    #
    def save_model(self, model_path, dimensions_path):
        torch.save(self.model.state_dict(), model_path)

        with open(dimensions_path, 'w') as f:
            json.dump({'input_size': self.X.shape[1], 'output_size': len(self.intents)}, f)

    def load_model(self,model_path, dimensions_path):
        with open(dimensions_path, 'r') as f:
            dimensions = json.load(f)
        
        self.model = ChatbotModel(dimensions['input_size'], dimensions['output_size'])
        self.model.load_state_dict(torch.load(model_path, weights_only=True))

    def process_message(self, input_message, threshold=0.6):
        words = self.tokenize_and_lemmatize(input_message)
        bag = self.bag_of_words(words)

        bag_tensor = torch.tensor([bag], dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            predictions = self.model(bag_tensor)

            # Convert logits → probabilities
            probs = F.softmax(predictions, dim=1)
            max_prob, predicted_class_index = torch.max(probs, dim=1)

            if max_prob.item() < threshold:
                predicted_intent = "fallback"
            else:
                predicted_intent = self.intents[predicted_class_index.item()]

            print(f"Predicted intent: {predicted_intent}, Confidence: {max_prob.item():.2f}")
            # Handle fallback
            if predicted_intent == "fallback":
                return "Sorry, I didn’t quite understand that."

            # Check for function mapping
            if self.functions_mappings and predicted_intent in self.functions_mappings:
                return self.functions_mappings[predicted_intent]()
            #Handle text response
            if self.intents_responses.get(predicted_intent):
                return random.choice(self.intents_responses[predicted_intent])
            
            else:
                return None

#other code for running it       
def get_stocks():
    stocks = ['APPL', 'META', 'NVDA', 'GS', 'MSFT']
    sample = random.sample(stocks, 3)
    print(f"[Function] Stocks: {sample}")
    return f"Here are some stocks from your portfolio: {', '.join(sample)}"

#Time function
def get_time():
    now = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[Function] Current time: {now}")
    return f"The current time is {now}."
#date function
def get_date():
    today = datetime.date.today().strftime("%B %d, %Y")
    print(f"[Function] Today's date: {today}")
    return f"Today’s date is {today}."
#joke function
def tell_joke():
    jokes = [
        "Why do Java developers wear glasses? Because they don’t C#!",
        "Why don’t programmers like nature? Too many bugs.",
        "I would tell you a UDP joke, but you might not get it."
    ]
    joke = random.choice(jokes)
    print(f"[Function] Joke: {joke}")
    return joke

    
if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    intents_path = os.path.join(script_dir, "intents.json")
    print("Looking for intents.json in:", intents_path)
    assistant = ChatbotAssistant(intents_path, function_mappings={
            'time': get_time,
            'date': get_date,
            'joke': tell_joke,
            'stocks': get_stocks
        }
    )
    assistant.parse_intents()
    assistant.prepare_data()
    
    # print("Intents parsed:", len(assistant.intents))
    # print("Documents parsed:", len(assistant.documents))
    # print("Vocabulary size:", len(assistant.vocabulary))
    # print("X shape:", assistant.X.shape)
    # print("y shape:", assistant.y.shape)
    assistant.train_model(batch_size=8, lr=0.001, epochs=100)

    assistant.save_model('chatbot_model.pth', 'dimensions.json')

    # assistant = ChatbotAssistant('intents.json', function_mappings = {'stocks': get_stocks})
    # assistant.parse_intents()
    # assistant.load_model('chatbot_model.pth', 'dimensions.json')

    while True:
        message = input('Enter your message: ')
        if message == '/quit':
            break

        print(assistant.process_message(message))






# chatbot = ChatbotAssistant('intents.json')
# print(chatbot.tokenize_and_lemmatize(''))

#Process Message old code at the top:
# OLD CODE
        # words = self.tokenize_and_lemmatize(input_message)#bring words into tokens
        # bag = self.bag_of_words(words)

        # bag_tensor = torch.tensor([bag], dtype=torch.float32)
        
        # self.model.eval()
        # #no longer training
        # with torch.no_grad():
        #     predictions = self.model(bag_tensor)

        #     predicted_class_index = torch.argmax(predictions, dim = 1).item() #mostly likely outcome
        #     #our string like greeting, programing stocks (identifier)
        #     predicted_intent = self.intents[predicted_class_index]

        #     if self.functions_mappings:
        #         if predicted_intent in self.functions_mappings:
        #             self.functions_mappings[predicted_intent]()

        #     if self.intents_responses[predicted_intent]:
        #         return random.choice(self.intents_responses[predicted_intent])
        #     else:
        #         return None
