import cv2

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
marker = cv2.aruco.generateImageMarker(aruco_dict, id=0, sidePixels=400)

# Add a white quiet-zone border required for reliable detection
marker_with_border = cv2.copyMakeBorder(
    marker, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255
)
cv2.imwrite("aruco_id0.png", marker_with_border)
