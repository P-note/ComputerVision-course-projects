import cv2
import numpy as np

### Part 1-1

smile = cv2.imread("./CV_Assignment_2_Images/smile.png" , cv2.IMREAD_GRAYSCALE)

def get_transformed_image(img, M):
    
    plane = np.zeros((801, 801))
    plane.fill(255)
    rows, cols = img.shape
    vert = int(rows // 2)
    horz = int(cols // 2)

    M_inv = np.linalg.inv(M)

    for y in range(-vert, vert+1):
        for x in range(-horz, horz+1):
            # Transform the coordinates (x, y) using the inverse matrix
            coords = M @ np.array([x, y, 1])
            coords_x, coords_y = int(coords[0]), int(coords[1])
            
            # plane[coords_y+400, coords_x+400] = img[int(y), int(x)]
            if -400 <= coords_x < 400 and -400 <= coords_y < 400:
                # plane[coords_y+400, coords_x+400] = img[y, x]
                plane[coords_y+400, coords_x+400] = img[y+vert, x+horz]

    
    # Draw arrows for coordinate system
    cv2.arrowedLine(plane, (400, 801), (400, 0), 0, 2)
    cv2.arrowedLine(plane, (0, 400), (801, 400), 0, 2)
        
    return plane

M = np.array([[1, 0, 0], 
              [0, 1, 0], 
              [0, 0, 1]])
plane = get_transformed_image(smile, M)

cv2.imshow("Plane", plane)
cv2.waitKey(0)
cv2.destroyAllWindows()
cv2.imwrite("plane_tf.png", plane)


### Part 1-2
rows, cols = smile.shape
cx, cy = cols / 2, rows / 2

while True:
    cv2.imshow("Plane", plane)
    
    key = cv2.waitKey(0)
    if key == ord('a'):  # Move left
        M[0, 2] -= 5
    elif key == ord('d'):  # Move right
        M[0, 2] += 5
    elif key == ord('w'):  # Move up
        M[1, 2] -= 5
    elif key == ord('s'):  # Move down
        M[1, 2] += 5
    elif key == ord('r'):  # Rotate counter-clockwise
        theta = np.radians(-5)
        R = np.array([[np.cos(theta), -np.sin(theta), 0],
                      [np.sin(theta), np.cos(theta), 0],
                      [0, 0, 1]])
        M = np.matmul(R, M)
    elif key == ord('t'):  # Rotate clockwise
        theta = np.radians(5)
        R = np.array([[np.cos(theta), -np.sin(theta), 0],
                      [np.sin(theta), np.cos(theta), 0],
                      [0, 0, 1]])
        M = np.matmul(R, M)
    elif key == ord('f'):  # Flip across y axis
        F = np.array([[-1, 0, 0],
                      [0, 1, 0],
                      [0, 0, 1]])
        M = np.matmul(F, M)
    elif key == ord('g'):  # Flip across x axis
        F = np.array([[1, 0, 0],
                      [0, -1, 0],
                      [0, 0, 1]])
        M = np.matmul(F, M)
    elif key == ord('x'):  # Shrink along x
        S = np.array([[0.95, 0, 0],
                      [0, 1, 0],
                      [0, 0, 1]])
        M = np.matmul(S, M)
    elif key == ord('c'):  # Enlarge along x
        S = np.array([[1.05, 0, 0],
                      [0, 1, 0],
                      [0, 0, 1]])
        M = np.matmul(S, M)
    elif key == ord('y'):  # Shrink along y
        S = np.array([[1, 0, 0],
                      [0, 0.95, 0],
                      [0, 0, 1]])
        M = np.matmul(S, M)
    elif key == ord('u'):  # Enlarge along y
        S = np.array([[1, 0, 0],
                      [0, 1.05, 0],
                      [0, 0, 1]])
        M = np.matmul(S, M)
    elif key == ord('h'):  # Restore
        M = M = np.array([[1, 0, 0], 
              [0, 1, 0], 
              [0, 0, 1]])
    elif key == ord('q'):
        break

    plane = get_transformed_image(smile, M)

cv2.destroyAllWindows()

