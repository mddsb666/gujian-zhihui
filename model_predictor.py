# backend/model_predictor.py
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import warnings
warnings.filterwarnings('ignore')

class GuJianClassifier:
    def __init__(self, model_path='gujian_classifier.pth'):
        """
        初始化分类器，加载训练好的模型
        注意：这个文件需要放在backend目录下
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {self.device}")
        
        # 1. 加载模型结构和权重
        try:
            # 首先加载保存的模型信息
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # 获取类别信息
            self.class_names = checkpoint.get('class_names', ['斗拱', '梁柱', '门窗', '瓦当', '屋脊兽'])
            num_classes = len(self.class_names)
            print(f"加载模型，类别: {self.class_names}, 数量: {num_classes}")
            
            # 2. 构建模型结构（必须和训练时完全一致）
            self.model = models.resnet18(pretrained=False)
            num_ftrs = self.model.fc.in_features
            self.model.fc = nn.Linear(num_ftrs, num_classes)
            
            # 3. 加载权重
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.to(self.device)
            self.model.eval()  # 设置为评估模式
            
            # 4. 获取最佳准确率
            self.best_accuracy = checkpoint.get('best_accuracy', 0.0)
            print(f"模型加载成功！最佳验证集准确率: {self.best_accuracy:.2%}")
            
        except Exception as e:
            print(f"模型加载失败: {e}")
            raise
        
        # 5. 定义图像预处理（必须和验证集val的预处理完全一致！）
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # 6. 构件描述信息（可以扩展这部分内容）
        self.component_descriptions = {
            '斗拱': '斗拱是中国古代建筑特有的结构构件，位于柱顶、额枋与屋顶之间，由斗形木块和弓形肘木纵横交错层叠构成，起到承重和装饰作用。',
            '梁柱': '梁柱是古建筑的主要承重结构，梁是水平方向的主要构件，柱是垂直方向的支撑构件，共同构成建筑的骨架。',
            '门窗': '古建筑门窗具有精美的雕刻和装饰，常见有格子窗、板门等，体现中国传统建筑的艺术特色。',
            '瓦当': '瓦当是古代建筑屋面瓦的构件，用于保护檐头，防止风雨侵蚀，常饰有图案和文字，具有装饰和实用功能。',
            '屋脊兽': '屋脊兽又称吻兽，安装在古建筑屋顶正脊两端，既有防水功能，也象征着辟邪和等级，常见有螭吻、嘲风等造型。'
        }

    def predict(self, image_bytes):
        """
        对上传的图片字节流进行预测
        :param image_bytes: 图片的二进制数据
        :return: 预测结果字典
        """
        try:
            # 1. 将字节流转换为PIL Image
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            
            # 2. 预处理
            input_tensor = self.transform(image)
            input_batch = input_tensor.unsqueeze(0).to(self.device)  # 增加一个批次维度
            
            # 3. 预测
            with torch.no_grad():
                output = self.model(input_batch)
            
            # 4. 获取预测结果
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            confidence, predicted_idx = torch.max(probabilities, 0)
            confidence = confidence.item()
            predicted_idx = predicted_idx.item()
            
            # 确保索引不越界
            if predicted_idx >= len(self.class_names):
                predicted_idx = 0
                
            predicted_class = self.class_names[predicted_idx]
            
            # 5. 获取描述
            description = self.component_descriptions.get(
                predicted_class, 
                f'这是{self.class_names[predicted_idx]}构件，是中国古代建筑的组成部分。'
            )
            
            # 6. 返回所有类别的置信度（用于前端可视化）
            all_confidences = probabilities.cpu().numpy().tolist()
            
            return {
                "status": "success",
                "building_part": predicted_class,
                "confidence": confidence,
                "description": description,
                "all_predictions": [
                    {"class": cls, "confidence": float(conf)} 
                    for cls, conf in zip(self.class_names, all_confidences)
                ],
                "model_accuracy": float(self.best_accuracy),
                "message": f"识别为：{predicted_class}，置信度{confidence:.2%}"
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"预测过程中出错: {str(e)}"
            }

# 创建一个全局的预测器实例，避免每次请求都重新加载模型
try:
    predictor = GuJianClassifier('gujian_classifier.pth')
    print("✅ 预测器初始化完成，准备接收请求")
except Exception as e:
    print(f"❌ 预测器初始化失败: {e}")
    predictor = None
