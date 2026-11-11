import os
import time
import math
import difflib
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

# Imports matching the existing prototypes
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from paddleocr import PaddleOCR
from deep_translator import MyMemoryTranslator
