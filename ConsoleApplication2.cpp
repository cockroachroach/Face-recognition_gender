#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>

using namespace cv;
using namespace cv::dnn;
using namespace std;

int main() {
    // 1. 打开摄像头
    VideoCapture cap(0);
    if (!cap.isOpened()) {
        cerr << "摄像头打开失败" << endl;
        return -1;
    }

    // 2. 加载人脸检测模型
    CascadeClassifier face_cascade;
    if (!face_cascade.load("haarcascade_frontalface_default.xml")) {
        cerr << "加载人脸检测模型失败" << endl;
        return -1;
    }

    // 3. 加载性别识别 DNN 模型
    string genderProto = "gender_deploy.prototxt";
    string genderModel = "gender_net.caffemodel";
    Net genderNet = readNetFromCaffe(genderProto, genderModel);

    vector<string> genderList = {"Male", "Female"};

    Mat frame;
    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        Mat gray;
        cvtColor(frame, gray, COLOR_BGR2GRAY);

        // 4. 检测人脸
        vector<Rect> faces;
        face_cascade.detectMultiScale(gray, faces, 1.1, 5, 0, Size(50, 50));

        for (auto face : faces) {
            // 5. 标记人脸
            rectangle(frame, face, Scalar(0, 255, 0), 2);

            // 6. 性别预测
            Mat faceROI = frame(face);
            Mat blob = blobFromImage(faceROI, 1.0, Size(227, 227), Scalar(78.4263377603, 87.7689143744, 114.895847746), false);
            genderNet.setInput(blob);
            Mat genderPreds = genderNet.forward();
            int maxIndex = genderPreds.at<float>(0) > genderPreds.at<float>(1) ? 0 : 1;
            string label = genderList[maxIndex];

            // 7. 显示性别
            putText(frame, label, Point(face.x, face.y - 10), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(255, 0, 0), 2);
        }

        imshow("Camera Face Gender Detection", frame);
        if (waitKey(1) == 27) break; // ESC退出
    }

    cap.release();
    destroyAllWindows();
    return 0;
}
