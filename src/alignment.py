import cv2

def check_alignment(real_image,cad_image):
    if real_image.shape!=cad_image.shape:
        cad_image=cv2.resize(
            cad_image,
            (real_image.shape[1],real_image.shape[0])
        )
    blended=cv2.addWeighted(
        real_image,0.5,
        cad_image,0.5,
        0
    )    
    return blended