# Geolocation-Model

Developing a Machine Learning model using CNN's and RNN's to correctly predict the country a photo was taken in given an image from GeoGuesser.

This project started at UVM in the Machine Learning course, taught by professor Safwan Wshah and I worked with Ehan Haque (https://github.com/ehannhoq).

---

## Dataset Information:
All data comes from the GeoLocation - Geoguessr Images dataset on Kaggle compiled by Rohan K. (https://www.kaggle.com/datasets/ubitquitin/geolocation-geoguessr-images-50k/data)

There are approximately 50,000 images in the dataset. Seperated into subfolders by country. 

---

## CNN Model Information: 
The first model is a basic Convolution Neural Network. There are three consecutive layers of convoutlion (Convolution Layer, ReLu, Max Pooling), followed by an average poolnig layer, a flattening layer, a fully connected layer, a dropout layer to reduce overftiting. The first model works with 1,000 images from each of Brazil, Japan and the United States, and outputs what it believes is the correct country. 

(![CNN Architecture Image](/images/CNN_Architecture.png)) 

---

## GradCam Analysis:
I used GradCam on the CNN model to see which parts of the image were being used when determining the country. This was mostly inconclusive for the first model, with there being almost no overarching correlation or pattern between the nations. However, in more suburban parts of the United States, the model would regularly look at the sidewalk and roofs of houses. Simiarly in Japan, the model looked a lot at the rooftops. It got more confused with images that didn't have buildings, and gave ambiguous answers to such images. Brazil was had the lowest accuracy, and looking through a bunch of images, I noticed that it focused a lot on the sky. 

Lastly, I used a few images of my own to test the model. First, I had a picture of a country road in Vermont, which the model incorrectly classified as Brazil, looking mainly at the skyline and clouds. Secondly, the model correctly identified the United States when given a picture of a Pennsylvnai highway exit, looking at signs and the skyline (pictured below).

(![Correctly Identified Picture, Pennsylvania, USA](/images/PennGradCam))
