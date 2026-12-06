import cv2

def augment(rgb, rng):
    if rng.random() < .5: rgb = cv2.flip(rgb,1)
    h,w = rgb.shape[:2]
    matrix = cv2.getRotationMatrix2D((w/2,h/2),float(rng.uniform(-15,15)),float(rng.uniform(1,1.1)))
    return cv2.warpAffine(rgb,matrix,(w,h),borderMode=cv2.BORDER_REFLECT_101)
