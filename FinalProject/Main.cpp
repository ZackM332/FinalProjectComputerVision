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


// main - 
// Preconditions: 
// Postconditions: 
int main(int argc, char* argv[]) {

	Mat image = imread("pippy.jpg");

	MSFD filterMSFD = MSFD();

	image = filterMSFD.filter(image);

	namedWindow("Filtered Image");
	imshow("Filtered Image", image);
	waitKey(0);
}