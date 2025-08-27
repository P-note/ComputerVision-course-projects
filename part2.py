import cv2
import numpy as np

img1 = cv2.imread('./CV_Assignment_2_Images/cv_desk.png', cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread('./CV_Assignment_2_Images/cv_cover.jpg', cv2.IMREAD_GRAYSCALE)
hp_cover = cv2.imread('./CV_Assignment_2_Images/hp_cover.jpg', cv2.IMREAD_GRAYSCALE)

def hamming_distance(desc1, desc2):
    return np.count_nonzero(desc1 != desc2)

def feature_matching(img1, img2):
    orb = cv2.ORB_create(nfeatures=1000)

    kp1 = orb.detect(img1, None)
    kp1, des1 = orb.compute(img1, kp1)
    kp2 = orb.detect(img2, None)
    kp2, des2 = orb.compute(img2, kp2)

    matches = list()
    # for i, d1 in enumerate(des1):
    #     j_idx = -1
    #     min_dist = float('inf')
    #     for j, d2 in enumerate(des2):
    #         dist = hamming_distance(d1, d2)
    #         if dist < min_dist:
    #             min_dist = dist
    #             j_idx = j
    #     matches.append((i, j_idx, min_dist))
    #     # print(min_dist)
    # matches.sort(key=lambda x: x[2])

    for i, d1 in enumerate(des1):
        dists = []
        for j, d2 in enumerate(des2):
            dist = hamming_distance(d1, d2)
            dists.append((dist, j))
        dists = sorted(dists, key=lambda x: x[0])
        if dists[0][0] < 0.81 * dists[1][0]:
            matches.append([i, dists[0][1], dists[0][0]])

    return matches, kp1, kp2

matches, kp1, kp2 = feature_matching(img1, img2)
top_matches = matches[:10]
print(len(matches))
print(len(top_matches))

top_matches_cv = list()

for i in top_matches:
    top_matches_cv.append(cv2.DMatch(i[0], i[1], i[2]))

img_matches = cv2.drawMatches(img1, kp1, img2, kp2, top_matches_cv, None, singlePointColor=None, flags=cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS)

cv2.imshow('Matches', img_matches)
cv2.waitKey(0)
cv2.destroyAllWindows()

sel_matches = matches[:15]

# srcP = np.array([kp2[i[1]].pt for i in sel_matches])
# destP = np.array([kp1[i[0]].pt for i in sel_matches])
srcP = np.array([kp2[i[1]].pt for i in sel_matches])
destP = np.array([kp1[i[0]].pt for i in sel_matches])


### 2-2. Normalization and Homography Estimation

def normalize(points):
    mean = np.mean(points, axis=0)
    points_re = points - np.array([mean[0], mean[1]])
    longest_dist = np.max(np.sqrt(np.sum((points - mean)**2, axis=1)))
    scale = np.sqrt(2) / longest_dist
    normalized_points = points_re * scale
    T = np.array([[scale, 0, -scale * mean[0]], 
                  [0, scale, -scale * mean[1]], 
                  [0, 0, 1]])
    return normalized_points, T

def compute_h(srcP, destP):
    srcP_norm, T_src = normalize(srcP)
    destP_norm, T_dest = normalize(destP)
    
    A = list()
    for i in range(len(srcP_norm)):
        x, y = srcP_norm[i][0], srcP_norm[i][1]
        x_prime, y_prime = destP_norm[i][0], destP_norm[i][1]
        A.append([-x, -y, -1, 0, 0, 0, x*x_prime, y*x_prime, x_prime])
        A.append([0, 0, 0, -x, -y, -1, x*y_prime, y*y_prime, y_prime])
    A = np.array(A)

    U, S, Vt = np.linalg.svd(A)
    H_norm = Vt[-1].reshape((3, 3)).astype(np.float64)

    # Homography = np.dot(np.linalg.inv(T_dest), np.dot(H_norm, T_src))
    # H = (np.linalg.inv(T_dest)* H_norm * T_src)
    H = np.linalg.inv(T_dest) @ H_norm @ T_src
    return H

H_normalization = compute_h(srcP, destP)

### 2-3. RANSAC for Homography Estimation

def compute_h_ransac(srcP, destP, th):
    max_inliers = []
    final_H = None
    
    for i in range(1000):
        idx = np.random.choice(len(srcP), 4, replace=False)
        H = compute_h(srcP[idx], destP[idx])
        
        srcP_hom = np.hstack((srcP, np.ones((srcP.shape[0], 1))))
        estimated_destP = np.dot(H, srcP_hom.T).T
        estimated_destP = estimated_destP[:, :2] / estimated_destP[:, 2:]

        distances = np.linalg.norm(destP - estimated_destP, axis=1)
        inliers = np.where(distances < th)[0]
        
        if len(inliers) > len(max_inliers):
            max_inliers = inliers
            final_H = H
    
    if final_H is not None:
        inlier_srcP = srcP[max_inliers]
        inlier_destP = destP[max_inliers]
        final_H = compute_h(inlier_srcP, inlier_destP)
    
    return final_H

H_ransac = compute_h_ransac(srcP, destP, th=5)

### 2-4. Image warping

def warp_images():
    img1 = cv2.imread('./CV_Assignment_2_Images/cv_desk.png', cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread('./CV_Assignment_2_Images/cv_cover.jpg', cv2.IMREAD_GRAYSCALE)

    H_normalization = compute_h(srcP, destP)
    H_ransac = compute_h_ransac(srcP, destP, th=5)

    warped_img_norm = cv2.warpPerspective(img2, H_normalization, (img1.shape[1], img1.shape[0]))
    warped_img_ransac = cv2.warpPerspective(img2, H_ransac, (img1.shape[1], img1.shape[0]))

    composed_norm = cv2.addWeighted(img1, 0.5, warped_img_norm, 0.5, 0)
    composed_ransac = cv2.addWeighted(img1, 0.5, warped_img_ransac, 0.5, 0)
    cv2.imshow('Warped Image (Normalization)', warped_img_norm)
    cv2.imshow('Composed Image (Normalization)', composed_norm)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.imshow('Warped Image (RANSAC)', warped_img_ransac)
    cv2.imshow('Composed Image (RANSAC)', composed_ransac)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

warp_images()


# ### 2-5. Image Stitching

def image_stitching(srcP, destP):
    img1 = cv2.imread('./CV_Assignment_2_Images/diamondhead-10.png')
    img2 = cv2.imread('./CV_Assignment_2_Images/diamondhead-11.png')

    # Extract ORB features and match points as in 2-1
    # For simplicity, assuming matched points are available

    # Warp the second image to the first image's perspective
    stitched_img = cv2.warpPerspective(img2, H_ransac, (img1.shape[1] + img2.shape[1], img1.shape[0]))
    stitched_img[0:img1.shape[0], 0:img1.shape[1]] = img1

    cv2.imshow('Stitched Image', stitched_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

image_stitching(srcP, destP)
