import cv2
import numpy as np

def preprocess(rgb, size=224, kernel_size=9, mode='morphology'):
    rgb = cv2.resize(rgb, (size,size), interpolation=cv2.INTER_CUBIC)
    if mode == 'rgb': return rgb
    if mode != 'morphology': raise ValueError('Unknown preprocessing mode')
    green = rgb[:,:,1]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(kernel_size,kernel_size))
    top = cv2.morphologyEx(green, cv2.MORPH_TOPHAT, kernel)
    bottom = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, kernel)
    enhanced = np.clip(green.astype(np.int16)+top.astype(np.int16)-bottom.astype(np.int16),0,255).astype(np.uint8)
    return np.repeat(enhanced[:,:,None],3,axis=2)
