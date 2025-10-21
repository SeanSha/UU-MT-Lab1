import os
from io import open
import torch

class Dictionary(object):
    def __init__(self):
        self.word2idx = {}
        self.idx2word = []

    def add_word(self, word):
        # If the word is not in the dictionary, add it to the dictionary.
        # every time we read a word, first we add it to the id2word list, and then we add it to the word2idx dictionary.
        # the word2idx dictionary is a dictionary that maps the word to the index.
        # To give you an example, if the word is "hello", the word2idx dictionary will be {<eos>: 0, "hello": 1} and the id2word list will be ["<eos>", "hello"].
        # the id2word list is a list that maps the index to the word.
        # the word2idx dictionary is a dictionary that maps the word to the index.
        if word not in self.word2idx:
            self.idx2word.append(word)
            self.word2idx[word] = len(self.idx2word) - 1
        return self.word2idx[word]

    def __len__(self):
        return len(self.idx2word)


class Corpus(object):
    def __init__(self, path):
        self.dictionary = Dictionary()
        self.train = self.tokenize(os.path.join(path, 'train.txt'))
        self.dev = self.tokenize(os.path.join(path, 'dev.txt'))
        self.test = self.tokenize(os.path.join(path, 'test.txt'))

    # Tokenize the data, generate the dictionary. 
    # It reads trhough the file line by line, and add the <eos> token to the end of each sentence.
    # Then, it adds the words to the dictionary.
    # Finally, it tokenizes the file content, 
    def tokenize(self, path):
        """Tokenizes a text file."""
        assert os.path.exists(path)
        # Add words to the dictionary
        with open(path, 'r', encoding="utf8") as f:
            for line in f:
                words = line.split() + ['<eos>']
                for word in words:
                    self.dictionary.add_word(word)

        # Tokenize file content
        with open(path, 'r', encoding="utf8") as f:
            idss = []
            for line in f:
                words = line.split() + ['<eos>']
                ids = []
                for word in words:
                    ids.append(self.dictionary.word2idx[word])
                # The reason we convert the ids to tensor is because we want to use the tensor operations later.
                idss.append(torch.tensor(ids).type(torch.int64))

                # The converted ids is a list of tensors, each tensor is a sentence.
                # We use torch.cat to concatenate the tensors to a single tensor.
                # The ids tensor is a single tensor that contains all the sentences.
            ids = torch.cat(idss)

        # the output is a single tensor that contains all the sentences. It will be used later for training.
        return ids