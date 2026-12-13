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

	std::vector<KeyPoint> keypoints1;
	Mat descriptors1;
	detector->detectAndCompute(image, noArray(), keypoints1, descriptors1);

	drawKeypoints(image, keypoints1, image);

	return image;
}

// KAZEKeypoints - 
// Preconditions: 
// Postconditions:
Mat KAZEKeypoints(Mat image) {
	Ptr<KAZE> detector = KAZE::create();

	std::vector<KeyPoint> keypoints1;
	Mat descriptors1;
	detector->detectAndCompute(image, noArray(), keypoints1, descriptors1);

	drawKeypoints(image, keypoints1, image);

	return image;
}

// BRISKKeypoints - 
// Preconditions: 
// Postconditions:
Mat BRISKKeypoints(Mat image) {
	Ptr<BRISK> detector = BRISK::create();

	std::vector<KeyPoint> keypoints1;
	Mat descriptors1;
	detector->detectAndCompute(image, noArray(), keypoints1, descriptors1);

	drawKeypoints(image, keypoints1, image);

	return image;
}

// ORBKeypoints - 
// Preconditions: 
// Postconditions:
Mat ORBKeypoints(Mat image) {
	Ptr<ORB> detector = ORB::create();

	std::vector<KeyPoint> keypoints1;
	Mat descriptors1;
	detector->detectAndCompute(image, noArray(), keypoints1, descriptors1);

	drawKeypoints(image, keypoints1, image);

	return image;
}

// evaluateFilter - 
// Preconditions: 
// Postconditions: 
void evaluateFilter(std::vector<std::string> inputFiles, std::string pathOut, double alphaMin, double alphaMax) {
	for (int i = 0; i < inputFiles.size(); i++) {

		std::cout << "Processing: " << inputFiles[i] << "\n";

		Mat image = imread(inputFiles[i]);

		std::cout << "Filtering image...\n";
		MSFD filterMSFD = MSFD();

		Mat imageFiltered = filterMSFD.filter(image, alphaMin, alphaMax);

		std::filesystem::path p(inputFiles[i]);
		cvtColor(image, image, COLOR_BGR2GRAY);

		// Evalutation
		// SIFT
		std::cout << "Detecting keypoints in original image with SIFT..\n";
		Mat imageSIFT = SIFTKeypoints(image);

		std::string outputName = pathOut + "\\Original+Sift_" + p.filename().string();
		imwrite(outputName, imageSIFT);


		std::cout << "Detecting keypoints in filtered image with SIFT..\n";
		Mat imageFilteredSIFT = SIFTKeypoints(imageFiltered);

		outputName = pathOut + "\\Filtered+Sift_" + p.filename().string();
		imwrite(outputName, imageFilteredSIFT);


		// KAZE
		std::cout << "Detecting keypoints in original image with KAZE..\n";
		Mat imageKAZE = KAZEKeypoints(image);

		outputName = pathOut + "\\Original+KAZE_" + p.filename().string();
		imwrite(outputName, imageKAZE);


		std::cout << "Detecting keypoints in filtered image with KAZE..\n";
		Mat imageFilteredKAZE = KAZEKeypoints(imageFiltered);

		outputName = pathOut + "\\Filtered+KAZE_" + p.filename().string();
		imwrite(outputName, imageFilteredKAZE);


		// BRISK
		std::cout << "Detecting keypoints in original image with BRISK..\n";
		Mat imageBRISK = BRISKKeypoints(image);

		outputName = pathOut + "\\Original+BRISK_" + p.filename().string();
		imwrite(outputName, imageBRISK);


		std::cout << "Detecting keypoints in filtered image with BRISK..\n";
		Mat imageFilteredBRISK = BRISKKeypoints(imageFiltered);

		outputName = pathOut + "\\Filtered+BRISK_" + p.filename().string();
		imwrite(outputName, imageFilteredBRISK);



		// ORB
		std::cout << "Detecting keypoints in original image with ORB..\n";
		Mat imageORB = ORBKeypoints(image);

		outputName = pathOut + "\\Original+ORB_" + p.filename().string();
		imwrite(outputName, imageORB);


		std::cout << "Detecting keypoints in filtered image with ORB..\n";
		Mat imageFilteredORB = ORBKeypoints(imageFiltered);

		outputName = pathOut + "\\Filtered+ORB_" + p.filename().string();
		imwrite(outputName, imageFilteredORB);
	}
}

// getFileNames - 
// https://www.geeksforgeeks.org/cpp/cpp-program-to-get-the-list-of-files-in-a-directory/
// Preconditions: 
// Postconditions: 
std::vector<std::string> getFileNames(std::string path) {

	struct stat sb;

	std::vector<std::string> inputFiles = {};

	std::cout << "Finding files in " << path << "...\n";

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

	return inputFiles;
}


// main - 
// Preconditions: 
// Postconditions: 
int main(int argc, char* argv[]) {

	if (argc != 3) {
		std::cout << "Need input and output directories as an argument\n";
		return 0;
	}

	std::string path = argv[1];
	std::string pathOut = argv[2];

	std::vector<std::string> inputFiles = getFileNames(path);

	evaluateFilter(inputFiles, pathOut, 0.5, 2.0);

	return 0;
}