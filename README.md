# Fish-Classification

Hello, my name is Wesley, and I developed a fish classification AI system. The model was trained on a image dataset and deployed on an NVIDIA Jetson Orin Nano. It's capable of identifying a variety of fish species, including Angelfish, Goldfish, Butterflyfish, Clownfish, and Gourami, among others.

## The Algorithm

The user selects a photo of one of the fish species from the dataset and runs it through the terminal. The AI then analyzes the image and determines which species it belongs to.

## Running this project (commands)

cd  jetson-inference/python/training/classification
cd - means it moves your terminals working location. 
jetson-inference/ - means the top-level folder for NVIDIA's jetson-inference project (deep learning inference library and examples for Jetson boards like the Orin Nano). 
python/training/classification/ — This means the subfolder that holds the Python-based tools for training image classification models (as opposed to object detection or segmentation, which live in sibling folders).

NET=models/fish - creates a variable called NET (no spaces around the =, which is required in bash)

models/fish_cls — a relative path pointing to a folder named fish_cls inside a models directory

DATASET=data/fish_cls
NET=... — creates a variable called NET (no spaces around the =, which is required in bash)
models/fish_cls — a relative path pointing to a folder named fish_cls inside models directory

imagenet.py --model=$NET/resnet18.onnx --input_blob=input_0 --output_blob=output_0 --labels=$DATASET/labels.txt $DATASET/test/(PATH_TO_IMAGE)/.jpg fish_test.jpg
imagenet.py — the jetson-inference script for running image classification inference (as opposed to detectnet.py for object detection, etc.)
--model=$NET/resnet18.onnx — points to your trained model file. Using the $NET variable from before, this expands to models/fish_cls/resnet18.onnx — the ONNX-exported version of your trained ResNet-18 fish classifier.
--input_blob=input_0 — tells the script the name of the model's input layer (a technical detail of how the ONNX graph is structured; input_0 is the standard name jetson-inference's export script uses).
--output_blob=output_0 — same idea, but for the output layer (where the class predictions come out).
--labels=$DATASET/labels.txt — points to a text file listing your class names in order (e.g., Angelfish, Goldfish, Butterflyfish, Clownfish, Gourami...). The model outputs a number, and this file maps that number back to a readable species name.
$DATASET/test/(PATH_TO_IMAGE)/.jpg — this is the input image to classify. (PATH_TO_IMAGE) is a placeholder — you'd replace it with an actual subfolder/filename, e.g. $DATASET/test/goldfish/03.jpg. As written literally with the parentheses, this won't work — it needs to be a real path.
fish_test.jpg — the output image: the script saves a copy of the input image with the predicted label and confidence percentage overlaid on it, so you can visually check if the model got it right.

https://docs.google.com/videos/d/16kc9orUEr_yP7-kKJ66pYRXA10Lab6vzvtQ5rdZPAO8/play?usp=sharing
