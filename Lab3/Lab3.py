import cv2
import functions

img_path = "image.png"
img_bgr = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

removed = functions.RemoveColor(img_rgb, sv_tolerance=185)
kmeaned = functions.KMeans(removed,k=2)
points = [(205, 40), (310, 90), (445, 210), (245, 425), (95, 290)]
count, result, showcase = functions.CountAreasInPolygon(kmeaned, img_rgb, points)
print(f"Buildings count in area: {count}")