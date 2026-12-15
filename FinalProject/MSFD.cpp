// MSFD.cpp
// Class file for MSFD (Mult-Scale Fractional Derivative) Filtering.
// Assumes that there is a matching header file within this project.
// Author: Zachary Morrison

#include "MSFD.h"

#include <math.h>
#include <map>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
using namespace cv;

// MSFD - Constructor Method for MSFD filtering
// Preconditions: None
// Postconditions: A MSFD object is created
MSFD::MSFD() {

}

// ~MSFD - Deconstructor Method for MSFD filtering
// Preconditions: The MSFD object exists
// Postconditions: The MSFD object is deleted
MSFD::~MSFD() {

}

// filter - Apply Multi-Scale Fractional Derivative filtering to a given image as defined in
// this article: https://ieeexplore.ieee.org/document/11044024
// Preconditions: Mat image is a valid image, aMin < aMax
// Postconditions: a filtered verison of Mat image is returned
Mat MSFD::filter(Mat image, double aMin, double aMax, int vRange, int eRange)
{
	cvtColor(image, image, COLOR_BGR2GRAY);

	Mat imageCopy = image.clone();

	// Normalized Variance and Enthropy calculation:
	std::vector<std::vector<double>> varMatrix(image.rows, std::vector<double>(image.cols, 0));
	std::vector<std::vector<double>> entMatrix(image.rows, std::vector<double>(image.cols, 0));
	double varMin = -1;
	double varMax = -1;
	double entMin = -1;
	double entMax = -1;
	// calculation
	for (int r = 0; r < image.rows; r++) {
		for (int c = 0; c < image.cols; c++) {
			// variance
			varMatrix[r][c] = variance(image, r, c, vRange);
			if (varMin > varMatrix[r][c] || varMin == -1) {
				varMin = varMatrix[r][c];
			}
			if (varMax < varMatrix[r][c]) {
				varMax = varMatrix[r][c];
			}

			// entropy
			entMatrix[r][c] = entropy(image, r, c, eRange);
			if (entMin > entMatrix[r][c] || entMin == -1) {
				entMin = entMatrix[r][c];
			}
			if (entMax < entMatrix[r][c]) {
				entMax = entMatrix[r][c];
			}
		}
	}
	// normalization
	for (int r = 0; r < image.rows; r++) {
		for (int c = 0; c < image.cols; c++) {
			// variance
			if (varMin < varMax) {
				varMatrix[r][c] = (varMatrix[r][c] - varMin) / (varMax - varMin);
			}
			else {
				varMatrix[r][c] = 0;
			}

			// entropy
			if (entMin < entMax) {
				entMatrix[r][c] = (entMatrix[r][c] - entMin) / (entMax - entMin);
			}
			else {
				entMatrix[r][c] = 0;
			}
		}
	}

	// alpha calculation
	std::vector<std::vector<double>> alphaMatrix(image.rows, std::vector<double>(image.cols, 0));
	for (int r = 0; r < image.rows; r++) {
		for (int c = 0; c < image.cols; c++) {
			alphaMatrix[r][c] = aMin + (aMax - aMin) * ((varMatrix[r][c] + entMatrix[r][c]) / 2);
		}
	}

	// main fractional derivative loop
	for (int r = 0; r < image.rows; r++) {
		for (int c = 0; c < image.cols; c++) {
			
			// Note to self: greyscale converted Mats use type uchar for each x, y
			double fdx = fractionalDerivaiveX(image, r, c, alphaMatrix[r][c]);
			double fdy = fractionalDerivaiveY(image, r, c, alphaMatrix[r][c]);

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

// fractionalDerivaiveX - Performs fractional derivative calculation on the x-axis for
// a given x, y center in Mat image
// Preconditions: Mat image is a greyscale image with each pixel represented by a uchar
// Postconditions: x-axis fractional derivative calculation results are returned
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

// fractionalDerivaiveY - Performs fractional derivative calculation on the y-axis for
// a given x, y center in Mat image
// Preconditions: Mat image is a greyscale image with each pixel represented by a uchar
// Postconditions: y-axis fractional derivative calculation results are returned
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

// variance - variance calculation in range eRange * 2 centered on x, y on Mat image
// uses a modified version of geeksforgeeks.org's C++ implementation of variance 
// https://www.geeksforgeeks.org/dsa/program-for-variance-and-standard-deviation-of-an-array/
// Preconditions: Mat image is a greyscale image with each pixel represented by a uchar
// Postconditions: The variance for the given area in Mat image is returned
double MSFD::variance(Mat image, int x, int y, int vRange)
{
	double sum = 0.0;
	double count = 0.0;
	for (int ix = -vRange; ix <= vRange; ix++) {
		if (x + ix < 0 || x + ix >= image.rows) {
			continue;
		}
		for (int iy = -vRange; iy <= vRange; iy++) {
			if (y + iy < 0 || y + iy >= image.cols) {
				continue;
			}

			sum += static_cast<double>(image.at<uchar>(x + ix, y + iy));
			count++;
		}
	}
	double mean = sum / count;

	double sqDiff = 0.0;
	for (int ix = -vRange; ix <= vRange; ix++) {
		if (x + ix < 0 || x + ix >= image.rows) {
			continue;
		}
		for (int iy = -vRange; iy <= vRange; iy++) {
			if (y + iy < 0 || y + iy >= image.cols) {
				continue;
			}

			sqDiff += (static_cast<double>(image.at<uchar>(x + ix, y + iy)) - mean) * 
				(static_cast<double>(image.at<uchar>(x + ix, y + iy)) - mean);
		}
	}

	return sqDiff;
}

// entropy - shannon entropy calculation in range eRange * 2 centered on x, y on Mat image
// uses a modified version of rosetta.org's C++ implementation of shannon entropy 
// https://rosettacode.org/wiki/Entropy#C++
// Preconditions: Mat image is a greyscale image with each pixel represented by a uchar
// Postconditions: The entropy for the given area in Mat image is returned
double MSFD::entropy(Mat image, int x, int y, int eRange)
{
	int count = 0;
	std::map<uchar, int> freq;
	for (int ix = -eRange; ix <= eRange; ix++) {
		if (x + ix < 0 || x + ix >= image.rows) {
			continue;
		}
		for (int iy = -eRange; iy <= eRange; iy++) {
			if (y + iy < 0 || y + iy >= image.cols) {
				continue;
			}

			freq[image.at<uchar>(x + ix, y + iy)]++;
			count++;
		}
	}

	double e = 0.0;

	for (std::pair<uchar, int> p : freq) {
		double f = static_cast<double>(p.second) / count;
		e -= f * (log(f) / log(2));
	}

	return e;
}

// alphaK - Calculates the Alpha-K coefficient for a given Alpha and K
// Preconditions: alpha and k are valid numbers
// Postconditions: The Alpha-K coefficient for the given Alpha and K is returned
double MSFD::alphaK(double alpha, int k)
{
	int absK = abs(k);

	return (tgamma(alpha + 1))/(tgamma(absK + 1) * tgamma(alpha - absK + 1));
}
