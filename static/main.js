document.addEventListener("DOMContentLoaded", function () {

    const menuButton = document.getElementById("menuToggle");

    const navigation = document.getElementById("navLinks");

    if (menuButton && navigation) {

        menuButton.addEventListener("click", function () {

            navigation.classList.toggle("open");

        });

        const links = navigation.querySelectorAll("a");

        links.forEach(function (link) {

            link.addEventListener("click", function () {

                navigation.classList.remove("open");

            });

        });

    }

});