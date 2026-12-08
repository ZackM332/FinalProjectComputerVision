// MSFD.cpp
// class file for MSFD (Mult-Scale Fractional Derivative) Filtering
// 
// Author: Zachary Morrison

#include "MSFD.h"

#include <math.h>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
using namespace cv;

// MSFD - Constructor Method for MSFD filtering
// Preconditions: 
// Postconditions: 
MSFD::MSFD() {

}

// ~MSFD - Deconstructor Method for MSFD filtering
// Preconditions: 
// Postconditions: 
MSFD::~MSFD() {

}

// filter - 
// Preconditions: 
// Postconditions: 
Mat MSFD::filter(Mat image)
{
	cvtColor(image, image, COLOR_BGR2GRAY);

	Mat imageCopy = image.clone();

	// Normalized Variance and Enthropy calculation:
	// todo

	

	for (int r = 0; r < image.rows; r++) {
		for (int c = 0; c < image.cols; c++) {
			
			// Note to self: greyscale converted Mats use type uchar for each x, y
			// also: I'm using a set alpha untill adaptive alpha is finished
			double fdx = fractionalDerivaiveX(image, r, c, 5);
			double fdy = fractionalDerivaiveY(image, r, c, 5);

			int filteredPixel = round(sqrt(fdx * fdx + fdy * fdy));

			if (filteredPixel < 0) {
				filteredPixel = 0;
			}
			if (filteredPixel > 255) {
				filteredPixel = 255;
			}

			imageCopy.at<uchar>(r, c) = static_cast<uchar>(filteredPixel);
		}
	}

	return imageCopy;
}

// fractionalDerivaiveX - 
// Preconditions: 
// Postconditions: 
double MSFD::fractionalDerivaiveX(Mat image, int x, int y, double alpha)
{
	double fdx = 0.0;

	for (int k = -alpha; k <= alpha; k++) {

		if (x + k < 0) {
			continue;
		}
		if (x + k >= image.rows) {
			break;
		}

		double ak = alphaK(alpha, k);
		fdx += ak * pow(-1.0, k) * (double)image.at<uchar>(x + k, y);
	}

	return fdx;
}

// fractionalDerivaiveY - 
// Preconditions: 
// Postconditions: 
double MSFD::fractionalDerivaiveY(Mat image, int x, int y, double alpha)
{
	double fdy = 0.0;

	for (int k = -alpha; k <= alpha; k++) {

		if (y + k < 0) {
			continue;
		}
		if (y + k >= image.cols) {
			break;
		}

		double ak = alphaK(alpha, k);
		fdy += ak * pow(-1.0, k) * (double)image.at<uchar>(x, y + k);
	}

	return fdy;
}

// alphaK - 
// Preconditions: 
// Postconditions: 
double MSFD::alphaK(double alpha, int k)
{
	int absK = abs(k);

	return (tgamma(alpha + 1))/(tgamma(absK + 1) * tgamma(alpha - absK + 1));
}
