#include "cpu_cv.h"

detection_result::detection_result(cv::Point offset, 
    float confidence, std::string object_class, 
    float angle, time_t timestamp, 
    cv::Rect box, 
    cv::RotatedRect rotated_box, 
    cv::Mat masks
) {
    this->offset = offset;
    this->confidence = confidence;
    this->object_class = object_class;
    this->timestamp = timestamp;
    this->angle = angle;
    this->box = box;

    // obb related rotated box, optional
    this->rotated_box = rotated_box;
    // segmentation related mask, optional
    this->masks = masks;
}

default_cv::default_cv(std::string model_path, std::vector<std::string> object_classes, int input_size, int output_channel, int output_dim1, int output_dim2, float conf_threshold, bool nms) {
    // Load the model
    model = cv::dnn::readNetFromONNX(model_path);

    // image size
    this->input_size = input_size;
    this->output_channel = output_channel;
    this->output_dim1 = output_dim1;
    this->output_dim2 = output_dim2;
    this->object_classes = object_classes;
    this->nms = nms;
    threshold = conf_threshold;

    // parameters for preprocessing the frame
    blob_param.datalayout = cv::DNN_LAYOUT_NCHW;
    blob_param.ddepth = CV_32F;
    blob_param.mean = cv::Scalar(0, 0, 0);
    blob_param.paddingmode = cv::dnn::DNN_PMODE_LETTERBOX;
    blob_param.scalefactor = cv::Scalar(1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0);
    blob_param.size = cv::Size(640, 640);
    blob_param.swapRB = true;
}      

cv::Mat default_cv::preprocess(cv::Mat frame) {
    frame_cpy = frame;
    cv::Mat blob;
	blob = cv::dnn::blobFromImageWithParams(frame, blob_param);

    return blob;
}

std::vector<cv::Mat> default_cv::inference(cv::Mat blob) {
    // Pass the frame to the model
    model.setInput(blob);
    std::vector<cv::Mat> output;
    model.forward(output, model.getUnconnectedOutLayersNames());
    
    return output;
}

std::vector<detection_result> default_cv::postprocess(std::vector<cv::Mat> result) {
    int dimension = result[0].size[1];
    int detection_nums = result[0].size[2];
    std::vector<detection_result> final_result;
    int center_x = frame_cpy.cols / 2;
    int center_y = frame_cpy.rows / 2;

    if(nms) {
        result[0] = result[0].reshape(0, dimension);
        for(int i = 0; i < dimension; i++) {
            float* cur_row_ptr = result[0].ptr<float>(i);
            float cur_threshold = cur_row_ptr[4];
            if(cur_threshold < threshold)  {
                break;
            }

            // make rectangle based on points (top left x, top left y), (bottom right x, bottom right y)
            cv::Rect bounds = cv::Rect(cv::Point2i(cur_row_ptr[0], cur_row_ptr[1]), cv::Point2i(cur_row_ptr[2], cur_row_ptr[3]));
            cv::Rect final_bounds = blob_param.blobRectToImageRect(bounds, cv::Size(frame_cpy.cols, frame_cpy.rows));

            time_t timestamp;
            std::time(&timestamp);

            final_result.push_back(detection_result(cv::Point((final_bounds.x + final_bounds.width / 2) - center_x, center_y - (final_bounds.y + final_bounds.height / 2)), cur_threshold, object_classes[int(cur_row_ptr[5])], 0, timestamp, final_bounds));
        }
    } else {
        std::vector<std::string> detected_object;
		std::vector<cv::Rect> bounding_box;
		std::vector<float> confidence;
		std::vector<int> indices;

        // Transpose the output for easier interpretation
        cv::Mat transposed;
        cv::transpose(result[0].reshape(1, dimension), transposed); 

        //Loop through the transposed result to get the data of all the good detections
        cv::Mat access_row;
        for (int i = 0; i < detection_nums; i++) {
            double max_conf;
            cv::Point conf_indx;
            access_row = transposed.row(i);

            //Find the class with the highest probability of a specific detection
            cv::minMaxLoc(access_row.colRange(4, dimension), nullptr, &max_conf, nullptr, &conf_indx);

            //If the probability is greater than or equal to threshold, append all the data into the vectors 
            if (max_conf >= threshold) {
                float* row_data = access_row.ptr<float>(0);
                float obj_center_x = row_data[0];
                float obj_center_y = row_data[1];
                float width = row_data[2];
                float height = row_data[3];
                int id = conf_indx.x;

                cv::Rect bounds = cv::Rect((obj_center_x - (width / 2)), (obj_center_y - (height / 2)), width, height);
                cv::Rect final_bounds = blob_param.blobRectToImageRect(bounds, cv::Size(frame_cpy.cols, frame_cpy.rows));

                bounding_box.push_back(final_bounds);
                confidence.push_back(max_conf);
                detected_object.push_back(object_classes[id]);
            }

        }

        //Use NMSBoxes method to filter out the overlapping bounding boxes
        cv::dnn::NMSBoxes(bounding_box, confidence, 0.4, 0.45, indices);

        cv::Rect n;
        // float area = 0;
        std::string object;
        for (int i : indices) {
            n = bounding_box[i];
            // area = bounding_box[i].width * bounding_box[i].height;
            object = detected_object[i];

            time_t timestamp;
            std::time(&timestamp);
            final_result.push_back(detection_result(cv::Point((n.x + n.width / 2) - center_x, center_y - (n.y + n.height / 2)), confidence[i], object, 0, timestamp, n));
        }
    }

    return final_result;
}

void default_cv::test(std::string frame_path, int camera_index, std::string video_link) {
    if(frame_path.empty() && camera_index < 0 && video_link.empty()) {
        std::cout << "Ensure you are passing in at least a frame path, or a video path or a camera index to use\n";
        exit(EXIT_FAILURE);
    }

    if(!frame_path.empty()) {
        // get frame from path
        cv::Mat frame = cv::imread(frame_path);
        
        if(frame.empty()) {
            std::cerr << "frame is empty\n";
            return;
        }

        // get model result
        std::vector<detection_result> result = postprocess(inference(preprocess(frame)));
        for(detection_result detected : result) {
            // draw box
            cv::rectangle(frame, detected.box, (0, 255, 0));
            std::cout << "object: " << detected.object_class << ", " << "conf: " << detected.confidence << " offset: " << detected.offset << "\n";
        }

        // display labeled image
        cv::imshow("test", frame);
        cv::waitKey(0);
    } else {
        cv::VideoCapture cap;

        if(camera_index != -1) {
            cap = cv::VideoCapture(camera_index);
        } else {
            cap = cv::VideoCapture(video_link);
        }

        if(!cap.isOpened()) {
            std::cerr << "Cannot open camera\n";
            return;
        }

        while(true) {
            cv::Mat frame;
            cap.read(frame);

            if(frame.empty()) {
                std::cerr << "Empty frame\n";
                return;
            }

            // get model result
            std::vector<detection_result> result = postprocess(inference(preprocess(frame)));
            for(detection_result detected : result) {
                // draw box
                cv::rectangle(frame, detected.box, (0, 255, 0));
                std::cout << "object: " << detected.object_class << ", " << "conf: " << detected.confidence << " offset: " << detected.offset << "\n";
            }

            // display labeled image
            cv::imshow("test", frame);
            cv::waitKey(33);
        }
    }
}

obb_cv::obb_cv(std::string model_path, std::vector<std::string> object_classes, int input_size, int output_channel, int output_dim1, int output_dim2, float conf_threshold, bool nms) {
    // Load the model
    model = cv::dnn::readNetFromONNX(model_path);

    // image size
    this->input_size = input_size;
    this->output_channel = output_channel;
    this->output_dim1 = output_dim1;
    this->output_dim2 = output_dim2;
    this->object_classes = object_classes;
    this->nms = nms;
    threshold = conf_threshold;

    // parameters for preprocessing the frame
    blob_param.datalayout = cv::DNN_LAYOUT_NCHW;
    blob_param.ddepth = CV_32F;
    blob_param.mean = cv::Scalar(0, 0, 0);
    blob_param.paddingmode = cv::dnn::DNN_PMODE_LETTERBOX;
    blob_param.scalefactor = cv::Scalar(1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0);
    blob_param.size = cv::Size(input_size, input_size);
    blob_param.swapRB = true;
    blob_param.borderValue = cv::Scalar(114, 114, 114);
}      

cv::Mat obb_cv::preprocess(cv::Mat frame) {
    frame_cpy = frame;
    cv::Mat blob;
	blob = cv::dnn::blobFromImageWithParams(frame, blob_param);

    return blob;
}

std::vector<cv::Mat> obb_cv::inference(cv::Mat blob) {
    // Pass the frame to the model
    model.setInput(blob);
    std::vector<cv::Mat> output;
    model.forward(output, model.getUnconnectedOutLayersNames());
    
    return output;
}

std::vector<detection_result> obb_cv::postprocess(std::vector<cv::Mat> result) {
    int dimension = result[0].size[1];
    int detection_nums = result[0].size[2];
    std::vector<detection_result> final_result;
    int center_x = frame_cpy.cols / 2;
    int center_y = frame_cpy.rows / 2;

    if(nms) {
        result[0] = result[0].reshape(0, dimension);
        for(int i = 0; i < dimension; i++) {
            float* cur_row_ptr = result[0].ptr<float>(i);
            float cur_threshold = cur_row_ptr[5];
            if(cur_threshold < threshold)  {
                break;
            }
            
            cv::Rect bounds = cv::Rect(cv::Point2i(cur_row_ptr[0], cur_row_ptr[1]), cv::Point2i(cur_row_ptr[2], cur_row_ptr[3]));
            cv::Rect final_bounds = blob_param.blobRectToImageRect(bounds, cv::Size(frame_cpy.cols, frame_cpy.rows));

            time_t timestamp;
            std::time(&timestamp);

            float rotation = cur_row_ptr[4];
            cv::RotatedRect rotated(cv::Point2f((final_bounds.x + final_bounds.width / 2), (final_bounds.y + final_bounds.height / 2)), cv::Size2f(final_bounds.width, final_bounds.height), rotation);

            final_result.push_back(detection_result(cv::Point((final_bounds.x + final_bounds.width / 2) - center_x, center_y - (final_bounds.y + final_bounds.height / 2)), cur_threshold, object_classes[cur_row_ptr[6]], rotation, timestamp, final_bounds, rotated));
        }
    } else {
        std::vector<std::string> detected_object;
		std::vector<cv::RotatedRect> bounding_box;
		std::vector<float> confidence;
		std::vector<int> indices;
        std::vector<float> angles;

        // Transpose the output for easier interpretation
        cv::Mat transposed;
        cv::transpose(result[0].reshape(1, dimension), transposed); 

        //Loop through the transposed result to get the data of all the good detections
        cv::Mat access_row;
        for (int i = 0; i < detection_nums; i++) {
            double max_conf;
            cv::Point conf_indx;
            access_row = transposed.row(i);

            //Find the class with the highest probability of a specific detection
            cv::minMaxLoc(access_row.colRange(4, dimension - 1), nullptr, &max_conf, nullptr, &conf_indx);

            //If the probability is greater than or equal to 0.4, append all the data into the vectors 
            if (max_conf >= threshold) {
                float* row_data = access_row.ptr<float>(0);
                float obj_center_x = row_data[0];
                float obj_center_y = row_data[1];
                float width = row_data[2];
                float height = row_data[3];
                float angle = row_data[dimension - 1];
                int id = conf_indx.x;

                // std::cout << obj_center_x << " " << obj_center_y << " " << width << " " << height << " " << angle << " " << id << " " << max_conf << "\n";
                cv::Rect bounds = cv::Rect((obj_center_x - (width / 2)), (obj_center_y - (height / 2)), width, height);
                cv::Rect final_bounds = blob_param.blobRectToImageRect(bounds, cv::Size(frame_cpy.cols, frame_cpy.rows));
                cv::RotatedRect final_bounds_rotated(cv::Point2f((final_bounds.x + final_bounds.width / 2), (final_bounds.y + final_bounds.height / 2)), cv::Size2f(final_bounds.width, final_bounds.height), angle);

                bounding_box.push_back(final_bounds_rotated);
                confidence.push_back(max_conf);
                detected_object.push_back(object_classes[id]);
                angles.push_back(angle);
            }

        }

        // Use NMSBoxes method to filter out the overlapping bounding boxes
        // Do rotated nms by passing in rotatedrect instead of rect
        cv::dnn::NMSBoxes(bounding_box, confidence, 0.4, 0.45, indices);

        cv::RotatedRect n;
        // float area = 0;
        std::string object;
        for (int i : indices) {
            n = bounding_box[i];
            // area = bounding_box[i].width * bounding_box[i].height;
            object = detected_object[i];

            time_t timestamp;
            std::time(&timestamp);

            final_result.push_back(detection_result(cv::Point((n.center.x) - center_x, center_y - (n.center.y)), confidence[i], object, angles[i], timestamp, cv::Rect(), n));
        }
    }

    return final_result;
}

void obb_cv::test(std::string frame_path, int camera_index, std::string video_link) {
    if(frame_path.empty() && camera_index < 0 && video_link.empty()) {
        std::cout << "Ensure you are passing in at least a frame path, or a video path or a camera index to use\n";
        exit(EXIT_FAILURE);
    }

    if(!frame_path.empty()) {
        // get frame from path
        cv::Mat frame = cv::imread(frame_path);
        
        if(frame.empty()) {
            std::cerr << "frame is empty\n";
            return;
        }

        // get model result
        std::vector<detection_result> result = postprocess(inference(preprocess(frame)));
        for(detection_result detected : result) {
            cv::RotatedRect rRect = detected.rotated_box;

            cv::Point2f vertices[4];
            rRect.points(vertices);
            for (int i = 0; i < 4; i++)
                cv::line(frame, vertices[i], vertices[(i+1)%4], cv::Scalar(0,255,0), 2);

            std::cout << "object: " << detected.object_class << ", " << "conf: " << detected.confidence << " offset: " << detected.offset << "\n";
        }

        // display labeled image
        cv::imshow("test", frame);
        cv::waitKey(0);
    } else {
        cv::VideoCapture cap;

        if(camera_index != -1) {
            cap = cv::VideoCapture(camera_index);
        } else {
            cap = cv::VideoCapture(video_link);
        }

        if(!cap.isOpened()) {
            std::cerr << "Cannot open camera\n";
            return;
        }

        while(true) {
            cv::Mat frame;
            cap.read(frame);

            if(frame.empty()) {
                std::cerr << "Empty frame\n";
                return;
            }

            // get model result
            std::vector<detection_result> result = postprocess(inference(preprocess(frame)));
            for(detection_result detected : result) {
                cv::RotatedRect rRect = detected.rotated_box;

                cv::Point2f vertices[4];
                rRect.points(vertices);
                for (int i = 0; i < 4; i++)
                    cv::line(frame, vertices[i], vertices[(i+1)%4], cv::Scalar(0,255,0), 2);

                std::cout << "object: " << detected.object_class << ", " << "conf: " << detected.confidence << " offset: " << detected.offset << "\n";
            }

            // display labeled image
            cv::imshow("test", frame);
            cv::waitKey(33);
        }
    }
}

segmentation_cv::segmentation_cv(std::string model_path, std::vector<std::string> object_classes, int input_size, int output_channel, int output_dim1, int output_dim2, float conf_threshold, bool nms) {
    // Load the model
    model = cv::dnn::readNetFromONNX(model_path);

    // image size
    this->input_size = input_size;
    this->object_classes = object_classes;
    this->nms = nms;
    threshold = conf_threshold;

    // parameters for preprocessing the frame
    blob_param.datalayout = cv::DNN_LAYOUT_NCHW;
    blob_param.ddepth = CV_32F;
    blob_param.mean = cv::Scalar(0, 0, 0);
    blob_param.paddingmode = cv::dnn::DNN_PMODE_LETTERBOX;
    blob_param.scalefactor = cv::Scalar(1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0);
    blob_param.size = cv::Size(input_size, input_size);
    blob_param.swapRB = true;
    // 114 is what Ultralytics used for their colors for paddings for the image
    blob_param.borderValue = cv::Scalar(114, 114, 114);
}      

cv::Mat segmentation_cv::preprocess(cv::Mat frame) {
    frame_cpy = frame;
    cv::Mat blob;
	blob = cv::dnn::blobFromImageWithParams(frame, blob_param);

    return blob;
}

std::vector<cv::Mat> segmentation_cv::inference(cv::Mat blob) {
    // Pass the frame to the model
    model.setInput(blob);
    std::vector<cv::Mat> output;
    model.forward(output, model.getUnconnectedOutLayersNames());
    
    return output;
}

std::vector<detection_result> segmentation_cv::postprocess(std::vector<cv::Mat> result) {
    // YOLO segmentation model have 2 outputs
    int output_0_dim1 = result[0].size[1];
    int output_0_dim2 = result[0].size[2];
    int output_1_dim1 = result[1].size[1];
    int output_1_dim2 = result[1].size[2];
    int output_1_dim3 = result[1].size[3];
    int center_x = frame_cpy.cols / 2;
    int center_y = frame_cpy.rows / 2;
    
    std::vector<detection_result> final_result;

    std::cout << "Segmentation mode nms: " << nms << "\n";

    if(nms) {
        // get rid of the batch number (1)
        result[0] = result[0].reshape(0, output_0_dim1);
        
        for(int i = 0; i < output_0_dim1; i++) {
            float* cur_row_ptr = result[0].ptr<float>(i);
            
            // mask coefficient
            cv::Mat temp = result[0].row(i).colRange(6, output_0_dim2);

            float cur_conf = cur_row_ptr[4];
            if(cur_conf < threshold) {
                break;
            }
            
            std::cout << "current conf: " << cur_conf << "\n";

            cv::Rect bounds = cv::Rect(cv::Point2i(cur_row_ptr[0], cur_row_ptr[1]), cv::Point2i(cur_row_ptr[2], cur_row_ptr[3]));
            cv::Rect final_bounds = blob_param.blobRectToImageRect(bounds, cv::Size(frame_cpy.cols, frame_cpy.rows));

            time_t timestamp;
            std::time(&timestamp);

            cv::Mat prototype_masks = result[1].reshape(0, output_1_dim1);
            // flatten the prototype mask into 2D since opencv cannot do 3D matrix multiplication
            prototype_masks = prototype_masks.reshape(1, output_1_dim1);

            // shape would be 1 x dim 2 * dim 3
            cv::Mat final_mask = temp * prototype_masks;

            // reshape back to (dim2, dim2)
            final_mask = final_mask.reshape(1, output_1_dim2);

            // NOTE: no need to apply sigmoid for now (helps reduce compute)
            // can be apply later if needed
            cv::exp(-final_mask, final_mask);
            final_mask = 1.0 / (1.0 + final_mask);

            final_result.push_back(detection_result(cv::Point((final_bounds.x + final_bounds.width / 2) - center_x, center_y - (final_bounds.y + final_bounds.height / 2)), cur_conf, object_classes[cur_row_ptr[5]], 0, timestamp, final_bounds, cv::RotatedRect{}, final_mask));
        } 
    } else {
        std::vector<std::string> detected_object;
		std::vector<cv::Rect> bounding_box;
		std::vector<float> confidence;
		std::vector<int> indices;
        std::vector<cv::Mat> masks;

        // Transpose the output for easier interpretation
        cv::Mat transposed;
        cv::transpose(result[0].reshape(1, output_0_dim1), transposed); 

        //Loop through the transposed result to get the data of all the good detections
        cv::Mat access_row;
        for (int i = 0; i < output_0_dim2; i++) {
            double max_conf;
            cv::Point conf_indx;
            access_row = transposed.row(i);

            //Find the class with the highest probability of a specific detection
            cv::minMaxLoc(access_row.colRange(4, output_0_dim1 - 32), nullptr, &max_conf, nullptr, &conf_indx);

            //If the probability is greater than or equal to 0.4, append all the data into the vectors 
            if (max_conf >= threshold) {
                float* row_data = access_row.ptr<float>(0);
                float top_left_x = row_data[0];
                float top_left_y = row_data[1];
                float width = row_data[2];
                float height = row_data[3];
                int id = conf_indx.x;

                cv::Mat temp = access_row.colRange(output_0_dim1 - 32, output_0_dim1);

                // std::cout << top_left_x << " " << top_left_y << " " << width << " " << height << " " << angle << " " << id << " " << max_conf << "\n";
                cv::Rect bounds = cv::Rect((top_left_x - (width / 2)), (top_left_y - (height / 2)), width, height);
                cv::Rect final_bounds = blob_param.blobRectToImageRect(bounds, cv::Size(frame_cpy.cols, frame_cpy.rows));

                cv::Mat prototype_masks = result[1].reshape(0, output_1_dim1);
                // flatten the prototype mask into 2D since opencv cannot do 3D matrix multiplication
                prototype_masks = prototype_masks.reshape(1, output_1_dim1);

                // shape would be 1 x dim 2 * dim 3
                cv::Mat final_mask = temp * prototype_masks;

                // reshape back to (dim2, dim2)
                final_mask = final_mask.reshape(1, output_1_dim2);

                // sigmoid to final mask to meaningful probabilities
                // instead of raw model output
                cv::exp(-final_mask, final_mask);
                final_mask = 1.0 / (1.0 + final_mask);

                // cv::threshold(final_mask, final_mask, 0.5, 1.0, cv::THRESH_TOZERO);

                bounding_box.push_back(final_bounds);
                confidence.push_back(max_conf);
                detected_object.push_back(object_classes[id]);
                masks.push_back(final_mask);
            }

        }

        // Use NMSBoxes method to filter out the overlapping bounding boxes
        // Do rotated nms by passing in rotatedrect instead of rect
        cv::dnn::NMSBoxes(bounding_box, confidence, threshold, 0.45, indices);

        cv::Rect n;
        // float area = 0;
        std::string object;
        for (int i : indices) {
            n = bounding_box[i];
            // area = bounding_box[i].width * bounding_box[i].height;
            object = detected_object[i];

            time_t timestamp;
            std::time(&timestamp);

            final_result.push_back(detection_result(cv::Point((n.x) - center_x, center_y - (n.y)), confidence[i], object, 0, timestamp, n, cv::RotatedRect{}, masks[i]));
        }
    }

    return final_result;
}

void segmentation_cv::test(std::string frame_path, int camera_index, std::string video_link) {
    if(frame_path.empty() && camera_index < 0 && video_link.empty()) {
        std::cout << "Ensure you are passing in at least a frame path, or a video path or a camera index to use\n";
        exit(EXIT_FAILURE);
    }
    if(!frame_path.empty()) {
        cv::Mat frame = cv::imread(frame_path);
        cv::Mat temp_overlay(frame.size(), CV_8UC1, cv::Scalar(0));
        
        if(!frame.empty()) {
            std::vector<detection_result> results = postprocess(inference(preprocess(frame)));

            for(detection_result result : results) {
                cv::Mat mask_vis;

                // normalize mask to grayscale 
                cv::normalize(result.masks, mask_vis, 0, 255, cv::NORM_MINMAX, CV_8U);
                // visualize the grayscale mask produced by model by producing an image of the mask
                cv::imwrite("raw_mask_test.png", mask_vis);

                // draw the bounding box
                cv::rectangle(frame, result.box, (0, 255, 0), 3);

                // resize the mask to fit the original frame dimension
                cv::Mat temp;
                cv::resize(result.masks, temp, cv::Size(input_size, input_size), (0, 0), (0, 0), cv::INTER_LINEAR);
                float scale = std::min(float(input_size) / frame.cols, float(input_size) / frame.rows);

                int new_w = frame.cols * scale, new_h = frame.rows * scale;

                int left = std::floor((input_size - new_w) / 2), top = std::floor((input_size - new_h) / 2);
                cv::Rect temp_crop(left, top, new_w, new_h);

                cv::Mat new_mask = temp(temp_crop);
                cv::Mat resized_mask;

                cv::resize(new_mask, resized_mask, cv::Size(frame.cols, frame.rows), (0, 0), (0, 0), cv::INTER_LINEAR);
                cv::Mat binary_mask;
                cv::threshold(resized_mask, binary_mask, 0.5, 255, cv::THRESH_BINARY);
                
                cv::Mat final_mask;
                binary_mask.convertTo(final_mask, CV_8UC1);

                cv::bitwise_or(temp_overlay, final_mask, temp_overlay);
                std::cout << "object: " << result.object_class << ", " << "conf: " << result.confidence << " offset: " << result.offset << "\n";
            }
        } else {
            std::cerr << "Frame cannot be read or is empty!\n";
            return;
        }

        cv::Mat temp_frame = frame.clone();

        // color of the mask
        cv::Mat colors(frame.size(), CV_8UC3, cv::Scalar(66, 212, 244));

        cv::Mat blended;
        cv::addWeighted(frame, 0.5, colors, 0.5, 0.0, blended);
        blended.copyTo(temp_frame, temp_overlay);

        cv::imshow("Test", temp_frame);
        cv::waitKey(0);
    } else {
        cv::VideoCapture cap;

        if(camera_index != -1) {
            cap = cv::VideoCapture(camera_index);
        } else {
            cap = cv::VideoCapture(video_link);
        }

        if(!cap.isOpened()) {
            std::cerr << "Cannot open camera\n";
            return;
        }

        while(true) {
            cv::Mat frame;
            
            cap.read(frame);
            cv::Mat temp_overlay(frame.size(), CV_8UC1, cv::Scalar(0));

            if(frame.empty()) {
                std::cerr << "Empty frame\n";
                return;
            }

            // get model result
            std::vector<detection_result> results = postprocess(inference(preprocess(frame)));

            for(detection_result result : results) {
                cv::Mat mask_vis;
                
                // normalize mask to grayscale 
                cv::normalize(result.masks, mask_vis, 0, 255, cv::NORM_MINMAX, CV_8U);
                // visualize the grayscale mask produced by model by producing an image of the mask
                cv::imwrite("raw_mask_test.png", mask_vis);
                // draw the bounding box
                cv::rectangle(frame, result.box, (0, 255, 0), 3);

                // resize the mask to fit the original frame dimension
                cv::Mat temp;
                cv::resize(result.masks, temp, cv::Size(input_size, input_size), (0, 0), (0, 0), cv::INTER_LINEAR);
                float scale = std::min(float(input_size) / frame.cols, float(input_size) / frame.rows);

                int new_w = frame.cols * scale, new_h = frame.rows * scale;

                int left = std::floor((input_size - new_w) / 2), top = std::floor((input_size - new_h) / 2);
                cv::Rect temp_crop(left, top, new_w, new_h);

                cv::Mat new_mask = temp(temp_crop);
                cv::Mat resized_mask;
                cv::resize(new_mask, resized_mask, cv::Size(frame.cols, frame.rows), (0, 0), (0, 0), cv::INTER_LINEAR);
                cv::Mat binary_mask;
                cv::threshold(resized_mask, binary_mask, 0.5, 255, cv::THRESH_BINARY);
                cv::Mat final_mask;
                binary_mask.convertTo(final_mask, CV_8UC1);

                cv::bitwise_or(temp_overlay, final_mask, temp_overlay);
                std::cout << "object: " << result.object_class << ", " << "conf: " << result.confidence << " offset: " << result.offset << "\n";
            }

            cv::Mat temp_frame = frame.clone();

            // color of the mask
            cv::Mat colors(frame.size(), CV_8UC3, cv::Scalar(66, 212, 244));

            cv::Mat blended;
            cv::addWeighted(frame, 0.5, colors, 0.5, 0.0, blended);
            blended.copyTo(temp_frame, temp_overlay);

            // display labeled image
            cv::imshow("test", temp_frame);
            cv::waitKey(33);
        }
    }
}