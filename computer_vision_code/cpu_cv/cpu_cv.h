#include <vector>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <iostream>
#include <fstream>
#include <chrono>
#include <ctime>

// unified result class
class detection_result {
    public:
        detection_result(cv::Point offset, float confidence, std::string object_class, float angle, time_t timestamp, cv::Rect box, cv::RotatedRect rotated_box = cv::RotatedRect{}, cv::Mat masks = cv::Mat{});
        cv::Point offset;
        float confidence;
        std::string object_class;
        float angle;
        time_t timestamp;
        cv::Rect box;
        cv::RotatedRect rotated_box;
        cv::Mat masks;
};

// main cv class
// use to enforce neccessary functions
class main_cv_class  {
    public:
        virtual cv::Mat preprocess(cv::Mat frame) = 0;
        virtual std::vector<cv::Mat> inference(cv::Mat blob) = 0;
        virtual std::vector<detection_result> postprocess(std::vector<cv::Mat> result) = 0;
        virtual void test(std::string frame_path = "", int camera_index = -1, std::string video_link = "") = 0;
        virtual ~main_cv_class() = default;
    
    protected:
        cv::dnn::Net model;
        std::vector<std::string> object_classes;
        bool nms;
};

// default object detection model
class default_cv : public main_cv_class {
    public:
        default_cv(std::string model_path, std::vector<std::string> object_classes, int input_size, int output_channel, int output_dim1, int output_dim2, float conf_threshold, bool nms = false);        
        cv::Mat preprocess(cv::Mat frame) override;
        std::vector<cv::Mat> inference(cv::Mat blob) override;
        std::vector<detection_result> postprocess(std::vector<cv::Mat> result) override;
        void test(std::string frame_path = "", int camera_index = -1, std::string video_link = "") override;
    private:
        int input_size, output_channel, output_dim1, output_dim2;
        float threshold;
        cv::Mat frame_cpy;
        cv::dnn::Image2BlobParams blob_param;
};

class obb_cv : public main_cv_class {
    public:
        obb_cv(std::string model_path, std::vector<std::string> object_classes, int input_size, int output_channel, int output_dim1, int output_dim2, float conf_threshold, bool nms = false);        
        cv::Mat preprocess(cv::Mat frame) override;
        std::vector<cv::Mat> inference(cv::Mat blob) override;
        std::vector<detection_result> postprocess(std::vector<cv::Mat> result) override;
        void test(std::string frame_path = "", int camera_index = -1, std::string video_link = "") override;
    private:
        int input_size, output_channel, output_dim1, output_dim2;
        float threshold;
        cv::Mat frame_cpy;
        cv::dnn::Image2BlobParams blob_param;
};

class segmentation_cv : public main_cv_class {
    public:
        segmentation_cv(std::string model_path, std::vector<std::string> object_classes, int input_size, int output_channel, int output_dim1, int output_dim2, float conf_threshold, bool nms = false);        
        cv::Mat preprocess(cv::Mat frame) override;
        std::vector<cv::Mat> inference(cv::Mat blob) override;
        std::vector<detection_result> postprocess(std::vector<cv::Mat> result) override;
        void test(std::string frame_path = "", int camera_index = -1, std::string video_link = "") override;
    private:
        int input_size, output_channel, output_dim1, output_dim2;
        float threshold;
        cv::Mat frame_cpy;
        cv::dnn::Image2BlobParams blob_param;
};