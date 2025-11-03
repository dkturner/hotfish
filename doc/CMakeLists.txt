set(DOXYGEN_IMAGE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/../doc/diagrams)
set(DOXYGEN_USE_MATHJAX YES)
set(DOXYGEN_PREDEFINED __CUDACC__)
doxygen_add_docs(hotfish-doc ${CMAKE_CURRENT_SOURCE_DIR}/../include/hotfish ALL)

