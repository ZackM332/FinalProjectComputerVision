// Main.cpp
// 
// Author: Zachary Morrison

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>

#include "MSFD.h"

#include <iostream>

#include <filesystem>
#include <string>
#include <sys/stat.h>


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

	if (argc != 3) {
		std::cout << "Need input and output directories as an argument\n";
		return 0;
	}

	// https://www.geeksforgeeks.org/cpp/cpp-program-to-get-the-list-of-files-in-a-directory/

	// Path to the directories
	std::string path = argv[1];
	std::string pathOut = argv[2];

	// This structure would distinguish a file from a
	// directory
	struct stat sb;

	std::vector<std::string> inputFiles = {};

	// Looping until all the items of the directory are
	// exhausted
	for (const auto& entry : std::filesystem::directory_iterator(path)) {

		// Converting the path to const char * in the
		// subsequent lines
		std::filesystem::path outfilename = entry.path();
		std::string outfilename_str = outfilename.string();
		const char* path = outfilename_str.c_str();

		// Testing whether the path points to a
		// non-directory or not If it does, displays path
		if (stat(path, &sb) == 0 && !(sb.st_mode & S_IFDIR)) {
			std::cout << outfilename_str << std::endl;
			inputFiles.push_back(outfilename_str);
		}
	}

	for (int i = 0; i < inputFiles.size(); i++) {

		std::cout << "Processing: " << inputFiles[i] << "\n";

		Mat image = imread(inputFiles[i]);

		MSFD filterMSFD = MSFD();

		image = filterMSFD.filter(image, 0.0, 5.0);

		// testing
		image = SIFTKeypoints(image);

		// saving image
		std::string outputName = pathOut + "\\Filtered+Sift#" + std::to_string(i) + ".jpg";
		imwrite(outputName, image);


		//namedWindow("Filtered Image");
		//imshow("Filtered Image", image);
		//waitKey(0);
	}

	return 0;
}