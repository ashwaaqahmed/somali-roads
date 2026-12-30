# Somali Road Condition Classifier

Upload a road photo. The app says whether the road is good, damaged or sandy.

Live app: https://somali-roads.streamlit.app

## How it works
1. MobileNetV2 turns the photo into numbers.
2. A first classifier checks if the photo shows a road.
3. A second classifier chooses the road type.

## Limits
Small cracks are hard to detect. Do not use the result for safety decisions.

## Data
The road photos come from three sources:
- photos I took myself
- images from public websites
- images from online maps

Extra public datasets used for the website model:
- Annotated Potholes Dataset (Chitholian, Kaggle)
- Cracks and Potholes in Road Images (Brazil)
- ImageNet sample images

The road photos I collected are not shared in this repository,
except for a few examples.

## About
Course project, Master of Data Science, SIMAD University.
AI tools helped with the code and the website.
