import cv2
import numpy as np
import os

def replace_red_with_white(input_folder, output_folder):
    """
    将 input_folder 下所有图片中的红色替换为白色，并保存到 output_folder
    :param input_folder: 输入图片文件夹路径
    :param output_folder: 输出图片文件夹路径
    """
    # 确保输出文件夹存在
    os.makedirs(output_folder, exist_ok=True)

    # 遍历输入文件夹中的所有文件
    for filename in os.listdir(input_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            # 读取图片
            img_path = os.path.join(input_folder, filename)
            img = cv2.imread(img_path)
            
            if img is None:
                print(f"警告：无法读取图片 {filename}，跳过处理")
                continue

            # 将图片从BGR转换为HSV颜色空间（更容易识别红色）
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

            # 定义红色的HSV范围（OpenCV中Hue范围是0-180）
            # 红色在HSV中的H值通常接近0或180（需要两个范围）
            lower_red1 = np.array([0, 70, 50])     # 低H值红色
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([160, 70, 50])   # 高H值红色
            upper_red2 = np.array([180, 255, 255])

            # 创建红色区域的掩膜
            mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
            mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
            red_mask = cv2.bitwise_or(mask1, mask2)

            # 将红色区域替换为白色
            img[red_mask != 0] = [255, 255, 255]  # BGR格式的白色

            # 保存图片（保持原文件名）
            output_path = os.path.join(output_folder, filename)
            cv2.imwrite(output_path, img)
            print(f"处理完成: {filename}")

    print("所有图片处理完毕！")

if __name__ == "__main__":
    input_folder = '/home/c515/zys/Real-Time-Crop-Recognition-and-Stem-Localization/dataset/trainstemlabel/'    # 替换为你的输入文件夹路径
    output_folder = '/home/c515/zys/Real-Time-Crop-Recognition-and-Stem-Localization/dataset/trainstemlabel_1'  # 替换为你的输出文件夹路径

    replace_red_with_white(input_folder, output_folder)
