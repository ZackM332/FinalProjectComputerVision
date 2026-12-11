// Main.cpp
// 
// Author: Zachary Morrison

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>

#include "MSFD.h"

//#include <iostream>

using namespace cv;

// SIFTKeypoints - 
// Preconditions: 
// Postconditions:
Mat SIFTKeypoints(Mat image) {
	Ptr<SIFT> detector = SIFT::create();

	std::vector<KeyPoint> keypoints1, keypoints2;
	Mat descriptors1, descriptors2;
	detector->detectAndCompute(image, noArray(), keypoints1, descriptors1);

	drawKeypoints(image, keypoints1, image);

	return image;
}


// main - 
// Preconditions: 
// Postconditions: 
int main(int argc, char* argv[]) {

	Mat image = imread("pippy.jpg");

	MSFD filterMSFD = MSFD();

	image = filterMSFD.filter(image, 0.0, 10.0);

	// testing
	image = SIFTKeypoints(image);

	namedWindow("Filtered Image");
	imshow("Filtered Image", image);
	waitKey(0);
}