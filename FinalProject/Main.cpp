// Main.cpp
// A program which reads files from an args-specified folder, makes a copy of each file filtered with
// a mulit-scale fractional derivative system, applies various keypoint descriptors to each image, and
// saves the keypoint-detected images to an args-specified output folder.
// Assumes that the user will include valid input and output directories as program arguments.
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

#include <chrono>


using namespace cv;

// SIFTKeypoints - Function for drawing keypoints on a given image using SIFT
// Preconditions: Assumes Mat image is a valid image
// Postconditions: Returns Mat image with keypoints drawn over it
Mat SIFTKeypoints(Mat image) {
	Ptr<SIFT> detector = SIFT::create();

	std::vector<KeyPoint> keypoints1;
	Mat descriptors1;
	detector->detectAndCompute(image, noArray(), keypoints1, descriptors1);

	drawKeypoints(image, keypoints1, image);

	return image;
}

// KAZEKeypoints - Function for drawing keypoints on a given image using KAZE
// Preconditions: Assumes Mat image is a valid image
// Postconditions: Returns Mat image with keypoints drawn over it
Mat KAZEKeypoints(Mat image) {
	Ptr<KAZE> detector = KAZE::create();

	std::vector<KeyPoint> keypoints1;
	Mat descriptors1;
	detector->detectAndCompute(image, noArray(), keypoints1, descriptors1);

	drawKeypoints(image, keypoints1, image);

	return image;
}

// BRISKKeypoints - Function for drawing keypoints on a given image using BRISK
// Preconditions: Assumes Mat image is a valid image
// Postconditions: Returns Mat image with keypoints drawn over it
Mat BRISKKeypoints(Mat image) {
	Ptr<BRISK> detector = BRISK::create();

	std::vector<KeyPoint> keypoints1;
	Mat descriptors1;
	detector->detectAndCompute(image, noArray(), keypoints1, descriptors1);

	drawKeypoints(image, keypoints1, image);

	return image;
}

// ORBKeypoints - Function for drawing keypoints on a given image using ORB
// Preconditions: Assumes Mat image is a valid image
// Postconditions: Returns Mat image with keypoints drawn over it
Mat ORBKeypoints(Mat image) {
	Ptr<ORB> detector = ORB::create();

	std::vector<KeyPoint> keypoints1;
	Mat descriptors1;
	detector->detectAndCompute(image, noArray(), keypoints1, descriptors1);

	drawKeypoints(image, keypoints1, image);

	return image;
}

// evaluateFilter - Creates filtered copies of a given set of input images and applies various
// keypoint descriptors to each image in order to make visual qualitative observations on the
// impact of multi-scale fractional derivative filtering.
// Preconditions: inputFiles contains valid directories for image files, pathOut contains a valid directory, alphaMin <= alphaMax
// Postconditions: Processed images will be saved in pathOut
void evaluateFilter(std::vector<std::string> inputFiles, std::string pathOut, double alphaMin, double alphaMax, int vRange, int eRange) {
	for (int i = 0; i < inputFiles.size(); i++) {

		std::cout << "Processing: " << inputFiles[i] << "\n";

		Mat image = imread(inputFiles[i]);

		std::cout << "Filtering image...\n";
		auto timeStart = std::chrono::high_resolution_clock::now();

		MSFD filterMSFD = MSFD();
		Mat imageFiltered = filterMSFD.filter(image, alphaMin, alphaMax, vRange, eRange);

		auto timeStop = std::chrono::high_resolution_clock::now();
		std::cout << "Time elapsed: " <<
			std::chrono::duration_cast<std::chrono::milliseconds>(timeStop - timeStart)
			<< "\n";

		std::filesystem::path p(inputFiles[i]);
		cvtColor(image, image, COLOR_BGR2GRAY);

		// Evalutation
		// SIFT
		std::cout << "Detecting keypoints in original image with SIFT..\n";

		timeStart = std::chrono::high_resolution_clock::now();
		Mat imageSIFT = SIFTKeypoints(image);
		timeStop = std::chrono::high_resolution_clock::now();
		std::cout << "Time elapsed: " << 
			std::chrono::duration_cast<std::chrono::milliseconds>(timeStop - timeStart) 
			<< "\n";

		std::string outputName = pathOut + "\\Original+Sift_" + p.filename().string();
		imwrite(outputName, imageSIFT);


		std::cout << "Detecting keypoints in filtered image with SIFT..\n";

		timeStart = std::chrono::high_resolution_clock::now();
		Mat imageFilteredSIFT = SIFTKeypoints(imageFiltered);
		timeStop = std::chrono::high_resolution_clock::now();
		std::cout << "Time elapsed: " <<
			std::chrono::duration_cast<std::chrono::milliseconds>(timeStop - timeStart)
			<< "\n";

		outputName = pathOut + "\\Filtered+Sift_" + p.filename().string();
		imwrite(outputName, imageFilteredSIFT);


		// KAZE
		std::cout << "Detecting keypoints in original image with KAZE..\n";

		timeStart = std::chrono::high_resolution_clock::now();
		Mat imageKAZE = KAZEKeypoints(image);
		timeStop = std::chrono::high_resolution_clock::now();
		std::cout << "Time elapsed: " <<
			std::chrono::duration_cast<std::chrono::milliseconds>(timeStop - timeStart)
			<< "\n";

		outputName = pathOut + "\\Original+KAZE_" + p.filename().string();
		imwrite(outputName, imageKAZE);


		std::cout << "Detecting keypoints in filtered image with KAZE..\n";

		timeStart = std::chrono::high_resolution_clock::now();
		Mat imageFilteredKAZE = KAZEKeypoints(imageFiltered);
		timeStop = std::chrono::high_resolution_clock::now();
		std::cout << "Time elapsed: " <<
			std::chrono::duration_cast<std::chrono::milliseconds>(timeStop - timeStart)
			<< "\n";

		outputName = pathOut + "\\Filtered+KAZE_" + p.filename().string();
		imwrite(outputName, imageFilteredKAZE);


		// BRISK
		std::cout << "Detecting keypoints in original image with BRISK..\n";

		timeStart = std::chrono::high_resolution_clock::now();
		Mat imageBRISK = BRISKKeypoints(image);
		timeStop = std::chrono::high_resolution_clock::now();
		std::cout << "Time elapsed: " <<
			std::chrono::duration_cast<std::chrono::milliseconds>(timeStop - timeStart)
			<< "\n";

		outputName = pathOut + "\\Original+BRISK_" + p.filename().string();
		imwrite(outputName, imageBRISK);


		std::cout << "Detecting keypoints in filtered image with BRISK..\n";

		timeStart = std::chrono::high_resolution_clock::now();
		Mat imageFilteredBRISK = BRISKKeypoints(imageFiltered);
		timeStop = std::chrono::high_resolution_clock::now();
		std::cout << "Time elapsed: " <<
			std::chrono::duration_cast<std::chrono::milliseconds>(timeStop - timeStart)
			<< "\n";

		outputName = pathOut + "\\Filtered+BRISK_" + p.filename().string();
		imwrite(outputName, imageFilteredBRISK);



		// ORB
		std::cout << "Detecting keypoints in original image with ORB..\n";

		timeStart = std::chrono::high_resolution_clock::now();
		Mat imageORB = ORBKeypoints(image);
		timeStop = std::chrono::high_resolution_clock::now();
		std::cout << "Time elapsed: " <<
			std::chrono::duration_cast<std::chrono::milliseconds>(timeStop - timeStart)
			<< "\n";

		outputName = pathOut + "\\Original+ORB_" + p.filename().string();
		imwrite(outputName, imageORB);


		std::cout << "Detecting keypoints in filtered image with ORB..\n";

		timeStart = std::chrono::high_resolution_clock::now();
		Mat imageFilteredORB = ORBKeypoints(imageFiltered);
		timeStop = std::chrono::high_resolution_clock::now();
		std::cout << "Time elapsed: " <<
			std::chrono::duration_cast<std::chrono::milliseconds>(timeStop - timeStart)
			<< "\n";

		outputName = pathOut + "\\Filtered+ORB_" + p.filename().string();
		imwrite(outputName, imageFilteredORB);
	}
}

// getFileNames - Retrieves the individual file directories from a given folder directories
// using a modified version of geeksforgeeks.org's implementation of a file list retrieval program.
// https://www.geeksforgeeks.org/cpp/cpp-program-to-get-the-list-of-files-in-a-directory/
// Preconditions: string path is a valid directory
// Postconditions: A vector containing individual file directories is returned
std::vector<std::string> getFileNames(std::string path) {

	struct stat sb;

	std::vector<std::string> inputFiles = {};

	std::cout << "Finding files in " << path << "...\n";

	for (const auto& entry : std::filesystem::directory_iterator(path)) {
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


// main - Primary method for filtering and keypoint analysing a given folder of
// image files for the purpose of evaluating mult-scale fractional derivative filtering.
// Preconditions: argv[] contains directories for image input and output.
// Postconditions: Processed verisons of images from the input path specified in argv[]
// will be saved in the output path specified in argv[].
int main(int argc, char* argv[]) {

	if (argc != 3) {
		std::cout << "Need input and output directories as an argument\n";
		return 0;
	}

	std::string path = argv[1];
	std::string pathOut = argv[2];

	std::vector<std::string> inputFiles = getFileNames(path);

	evaluateFilter(inputFiles, pathOut, 0.5, 2.0, 2, 2);

	return 0;
}