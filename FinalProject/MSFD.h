// MSFD.h
// Header file for MSFD (Mult-Scale Fractional Derivative) Filtering.
// Assumes that a class implementation exists within the project (MSFD.cpp).
// Author: Zachary Morrison

#ifndef MSFD_H

#define MSFD_H

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
using namespace cv;

class MSFD
{
public:
	MSFD();
	~MSFD();

	Mat filter(Mat image, double aMin, double aMax, int vRange, int eRange);

private:

	double fractionalDerivaiveX(Mat image, int x, int y, double alpha);
	double fractionalDerivaiveY(Mat image, int x, int y, double alpha);

	double entropy(Mat image, int x, int y, int eRange);
	double variance(Mat image, int x, int y, int vRange);

	double alphaK(double alpha, int k);

	double normalize(double val, double min, double max);
};


#endif // !MSFD_H
