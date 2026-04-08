import cv2
import numpy as np
from scipy.spatial import distance


def load_video_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames


def preprocess_frames(frames, target_size):
    preprocessed_frames = []
    for frame in frames:
        frame = cv2.resize(frame, target_size)
    
        preprocessed_frames.append(frame)
    return preprocessed_frames

def histogram_difference(frame1, frame2):
    hist1 = cv2.calcHist([frame1], [0], None, [256], [0, 256]).flatten()
    hist2 = cv2.calcHist([frame2], [0], None, [256], [0, 256]).flatten()
    return distance.euclidean(hist1, hist2)

# Function to select keyframes based on histogram difference
def select_keyframes(frames, threshold):
    keyframes = [frames[0]]  # Add the first frame as a keyframe
    for i in range(1, len(frames)):
        if histogram_difference(frames[i - 1], frames[i]) > threshold:
            keyframes.append(frames[i])
    return keyframes

def display_video(test_path):
    video_capture = cv2.VideoCapture(test_path)
    
    if not video_capture.isOpened():
        print("Error: Unable to open video file")
        exit()
    while True:
        ret, frame = video_capture.read()
    
        if not ret:
            break
    
        cv2.imshow('Video', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    video_capture.release()
    cv2.destroyAllWindows()
    
    












